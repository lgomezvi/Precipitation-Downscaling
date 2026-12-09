"""Deterministic U-Net baseline, MSE loss in model space. Owner: T1.

Train, then write val predictions:
    PYTHONPATH=src python -m aml.unet --config configs/unet.yaml
Only write predictions from best.pt (e.g. test on Day 7):
    PYTHONPATH=src python -m aml.unet --config configs/unet.yaml --predict-only test --allow-test

Resumes from checkpoints/unet/last.pt automatically, saves last.pt every 15 minutes and at
the end of every epoch, and keeps best.pt by val MAE (mm/h) on the val eval subset.
The time budget counts total training time across Colab sessions.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from aml import data, paths, terrain
from aml.backbone import UNetBackbone
from aml.metrics import mae

MODEL = "unet"
DEFAULTS = {
    "model": MODEL, "use_terrain": False,
    "seed": 42, "amp": True, "batch_size": 32, "lr": 2e-4, "weight_decay": 1e-4,
    "max_epochs": 30, "budget_hours": 1.0, "checkpoint_every_min": 15,
    "num_workers": 2, "max_steps": None, "predict_batch": 128,
}


def load_config(path=None, **overrides) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        with open(path) as f:
            cfg.update(yaml.safe_load(f) or {})
    cfg.update(overrides)
    return cfg


def build_model(use_terrain: bool = False) -> UNetBackbone:
    return UNetBackbone(in_ch=3 if use_terrain else 1, out_ch=1)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, x_mmh: np.ndarray, n_members: int = 1, batch_size: int = 128,
            static: np.ndarray | None = None) -> np.ndarray:
    """x_mmh: (B, 64, 64) mm/h. Returns (B, n_members, 64, 64) mm/h, float32, >= 0.

    Deterministic: all members are identical copies. Automatically appends static terrain
    channels when the model was built with in_ch == 3 (T5 ablation).
    """
    model.eval()
    dev = next(model.parameters()).device
    needs_static = model.inp.in_channels == 3
    s_t = None
    if needs_static:
        s_arr = terrain.load_static() if static is None else np.asarray(static, dtype=np.float32)
        s_t = torch.from_numpy(s_arr)[None].to(dev)
    out = []
    for i in range(0, len(x_mmh), batch_size):
        x = np.asarray(x_mmh[i:i + batch_size], dtype=np.float32)
        z = torch.from_numpy(data.to_model_space(x))[:, None].to(dev)
        if needs_static:
            z = torch.cat([z, s_t.expand(len(x), -1, -1, -1)], dim=1)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            zhat = model(z)
        out.append(data.from_model_space(zhat.float().cpu().numpy()[:, 0]))
    y = np.concatenate(out).astype(np.float32)
    return np.repeat(y[:, None], n_members, axis=1)


def _save(path, model, opt, scaler, state):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "scaler": scaler.state_dict(), **state}, tmp)
    tmp.replace(path)  # atomic: a disconnect mid-save never corrupts last.pt


def train(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = _device()
    amp = bool(cfg["amp"]) and dev.type == "cuda"
    model_name = cfg.get("model", MODEL)
    use_terrain = bool(cfg.get("use_terrain", False))
    static = terrain.load_static() if use_terrain else None

    X, Y, _ = data.load_split("train")
    idx = np.load(paths.idx_train_path())
    Xv, Yv, _ = data.load_split("val")
    eidx = np.load(paths.eval_idx_path("val"))
    xv, yv = np.asarray(Xv[eidx]), np.asarray(Yv[eidx])

    dataset = (terrain.TerrainDataset(X, Y, static, idx) if use_terrain
               else data.DownscalingDataset(X, Y, idx))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], drop_last=True, pin_memory=dev.type == "cuda",
        generator=torch.Generator().manual_seed(cfg["seed"]))

    model = build_model(use_terrain=use_terrain).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)

    ckdir = paths.checkpoint_dir(model_name)
    ckdir.mkdir(parents=True, exist_ok=True)
    last, best_path = ckdir / "last.pt", ckdir / "best.pt"
    state = {"epoch": 0, "step": 0, "elapsed": 0.0, "best_val_mae": float("inf"),
             "history": [], "config": cfg}
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state.update({k: ck[k] for k in ("epoch", "step", "elapsed", "best_val_mae", "history")})
        print(f"resumed from {last}: epoch {state['epoch']}, {state['elapsed'] / 60:.1f} min used")

    budget = cfg["budget_hours"] * 3600
    every = cfg["checkpoint_every_min"] * 60
    t0, last_save = time.time() - state["elapsed"], time.time()
    out_of_time = False
    while state["epoch"] < cfg["max_epochs"] and not out_of_time:
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=amp):
                loss = F.mse_loss(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
            state["step"] += 1
            state["elapsed"] = time.time() - t0
            if state["elapsed"] >= budget or (cfg["max_steps"] and state["step"] >= cfg["max_steps"]):
                out_of_time = True
                break
            if time.time() - last_save >= every:  # mid-epoch save; resume restarts this epoch
                _save(last, model, opt, scaler, state)
                last_save = time.time()

        val_mae = mae(predict(model, xv, 1, cfg["predict_batch"], static=static), yv)
        state["epoch"] += 1
        state["history"].append({"epoch": state["epoch"], "train_loss": float(np.mean(losses)),
                                 "val_mae": val_mae, "minutes": state["elapsed"] / 60})
        print(f"epoch {state['epoch']}: train mse {np.mean(losses):.5f}, val MAE {val_mae:.4f} "
              f"mm/h, {state['elapsed'] / 60:.1f} min")
        if val_mae < state["best_val_mae"]:
            state["best_val_mae"] = val_mae
            _save(best_path, model, opt, scaler, state)
        _save(last, model, opt, scaler, state)
        last_save = time.time()
    return state


def load_best(device=None, model_name: str = MODEL) -> UNetBackbone:
    dev = device or _device()
    ck = torch.load(paths.checkpoint_dir(model_name) / "best.pt", map_location=dev, weights_only=False)
    use_terrain = bool(ck.get("config", {}).get("use_terrain", False))
    model = build_model(use_terrain=use_terrain).to(dev)
    model.load_state_dict(ck["model"])
    return model


def write_preds(split: str, allow_test: bool = False, batch_size: int = 128,
                model_name: str = MODEL) -> np.ndarray:
    """Predict the split's eval subset with best.pt -> preds/{model}_{split}.npy (N, 1, 64, 64) f16."""
    X, _, _ = data.load_split(split, allow_test=allow_test)
    eidx = np.load(paths.eval_idx_path(split))
    pred = predict(load_best(model_name=model_name), np.asarray(X[eidx]), 1, batch_size)
    out = paths.preds_path(model_name, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, pred.astype(np.float16))
    print(f"wrote {out} {pred.shape}")
    return pred


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/unet.yaml")
    p.add_argument("--predict-only", choices=data.SPLITS, help="skip training")
    p.add_argument("--allow-test", action="store_true", help="Day 7 only")
    a = p.parse_args()
    cfg = load_config(a.config)
    model_name = cfg.get("model", MODEL)
    if a.predict_only:
        write_preds(a.predict_only, a.allow_test, cfg["predict_batch"], model_name=model_name)
        return
    state = train(cfg)
    print(f"best val MAE {state['best_val_mae']:.4f} mm/h")
    write_preds("val", batch_size=cfg["predict_batch"], model_name=model_name)


if __name__ == "__main__":
    main()
# done
