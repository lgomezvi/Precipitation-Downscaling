"""Conditional DDPM with cosine schedule, v-prediction, EMA 0.999, DDIM sampling. Owner: T2.

Supports two modes via config:
- Direct (default, residual=False): diffuses target Y in [-1, 1] conditioned on ERA5 X (in_ch=2).
- Residual (CorrDiff style, residual=True): loads the frozen T1 U-Net (checkpoints/unet/best.pt),
  diffuses the model-space residual r = z_Y - z_unet in [-1, 1] conditioned on [X, z_unet] (in_ch=3).

Train, then write val predictions (M = 10):
    PYTHONPATH=src python -m aml.diffusion --config configs/diffusion.yaml
    PYTHONPATH=src python -m aml.diffusion --config configs/diffusion_residual.yaml
Only write predictions from best.pt (e.g. test on Day 7):
    PYTHONPATH=src python -m aml.diffusion --config configs/diffusion.yaml --predict-only test --allow-test

Resumes from checkpoints/{model}/last.pt automatically, saves last.pt every 15 minutes and
at the end of every epoch, and keeps best.pt by val CRPS (mm/h) on eval_idx_val.
"""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from aml import data, paths
from aml.backbone import UNetBackbone
from aml.metrics import crps

MODEL = "diffusion"
DEFAULTS = {
    "model": MODEL, "residual": False,
    "seed": 42, "amp": True, "batch_size": 32, "lr": 2e-4, "weight_decay": 1e-4,
    "max_epochs": 60, "budget_hours": 8.0, "checkpoint_every_min": 15,
    "num_workers": 2, "max_steps": None, "predict_batch": 128,
    "timesteps": 1000, "ddim_steps": 50, "ema_decay": 0.999, "n_members": 10,
    "eval_every": 2, "subset_frac": 1.0,
}


def load_config(path=None, **overrides) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        with open(path) as f:
            cfg.update(yaml.safe_load(f) or {})
    cfg.update(overrides)
    return cfg


def build_model(residual: bool = False) -> UNetBackbone:
    """Direct: [x_t, x_u] (in_ch=2). Residual: [r_t, x_u, z_unet_u] (in_ch=3)."""
    return UNetBackbone(in_ch=3 if residual else 2, out_ch=1, time_embed=True)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_frozen_unet(dev) -> UNetBackbone:
    """Load the frozen T1 U-Net checkpoint for CorrDiff-style residual diffusion."""
    from aml.unet import load_best as load_unet_best
    u = load_unet_best(device=dev).eval()
    for p in u.parameters():
        p.requires_grad_(False)
    return u


def cosine_schedule(timesteps: int = 1000, s: float = 0.008) -> tuple[torch.Tensor, torch.Tensor]:
    """Nichol & Dhariwal cosine schedule -> (sqrt_alpha_bar, sqrt_one_minus_alpha_bar)."""
    t = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    f = torch.cos(((t / timesteps) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
    alpha_bar = (f / f[0])[1:].clamp(1e-5, 0.9999)
    return alpha_bar.sqrt().float(), (1.0 - alpha_bar).sqrt().float()


def _update_ema(ema_model, model, decay: float, step: int) -> None:
    d = min(decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(d).add_(mp.detach(), alpha=1.0 - d)


@torch.no_grad()
def ddim_sample(model, x_cond_u: torch.Tensor, ddim_steps: int = 50,
                timesteps: int = 1000, generator=None) -> torch.Tensor:
    """Sample u in [-1, 1] given condition x_cond_u (B, C, 64, 64) via DDIM (eta=0)."""
    dev = x_cond_u.device
    sqrt_ab, sqrt_1m = cosine_schedule(timesteps)
    sqrt_ab, sqrt_1m = sqrt_ab.to(dev), sqrt_1m.to(dev)
    steps = np.linspace(timesteps - 1, 0, ddim_steps, dtype=int)

    x_t = torch.randn((x_cond_u.shape[0], 1, *x_cond_u.shape[2:]), device=dev,
                      dtype=torch.float32, generator=generator)
    for i, t in enumerate(steps):
        t_batch = torch.full((x_cond_u.shape[0],), int(t), device=dev, dtype=torch.long)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            v = model(torch.cat([x_t, x_cond_u], dim=1), t_batch).float()
        sa, s1 = sqrt_ab[t], sqrt_1m[t]
        x0 = (sa * x_t - s1 * v).clamp(-1.0, 1.0)
        if i == len(steps) - 1:
            x_t = x0
            break
        t_prev = int(steps[i + 1])
        eps = (x_t - sa * x0) / s1
        x_t = sqrt_ab[t_prev] * x0 + sqrt_1m[t_prev] * eps
    return x_t


@torch.no_grad()
def predict(model, x_mmh: np.ndarray, n_members: int = 10, ddim_steps: int = 50,
            timesteps: int = 1000, batch_size: int = 128, seed: int | None = None,
            base_unet=None) -> np.ndarray:
    """x_mmh: (B, 64, 64) mm/h. Returns (B, n_members, 64, 64) mm/h, float32, >= 0."""
    model.eval()
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed) if seed is not None else None
    n = len(x_mmh)
    residual = model.inp.in_channels == 3
    z_x = data.to_model_space(np.asarray(x_mmh, dtype=np.float32))
    x_u = data.to_diffusion_space(z_x)

    if residual:
        u_net = _load_frozen_unet(dev) if base_unet is None else base_unet.eval()
        z_base_list = []
        for i in range(0, n, batch_size):
            zt = torch.from_numpy(z_x[i:i + batch_size])[:, None].to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                z_base_list.append(u_net(zt).float().clamp(0.0, 1.0).cpu().numpy()[:, 0])
        z_base = np.concatenate(z_base_list)
        cond_all = np.stack([x_u, data.to_diffusion_space(z_base)], axis=1)  # (N, 2, 64, 64)
        z_base_rep = np.repeat(z_base, n_members, axis=0)
    else:
        cond_all = x_u[:, None]  # (N, 1, 64, 64)
        z_base_rep = None

    cond_rep = np.repeat(cond_all, n_members, axis=0)
    out = []
    for i in range(0, len(cond_rep), batch_size):
        xc = torch.from_numpy(cond_rep[i:i + batch_size]).to(dev)
        u = ddim_sample(model, xc, ddim_steps=ddim_steps, timesteps=timesteps, generator=gen)
        u_np = u.cpu().numpy()[:, 0]
        if residual:
            z = np.clip(z_base_rep[i:i + batch_size] + u_np, 0.0, 1.0)
        else:
            z = data.from_diffusion_space(u_np)
        out.append(data.from_model_space(z))
    y = np.concatenate(out).astype(np.float32)
    return y.reshape(n, n_members, 64, 64)


def _save(path, model, ema_model, opt, scaler, state):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "ema": ema_model.state_dict(),
                "opt": opt.state_dict(), "scaler": scaler.state_dict(), **state}, tmp)
    tmp.replace(path)


def train(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = _device()
    amp = bool(cfg["amp"]) and dev.type == "cuda"
    residual = bool(cfg["residual"])
    model_name = cfg["model"]
    T = int(cfg["timesteps"])
    sqrt_ab, sqrt_1m = cosine_schedule(T)
    sqrt_ab, sqrt_1m = sqrt_ab.to(dev), sqrt_1m.to(dev)
    base_unet = _load_frozen_unet(dev) if residual else None

    X, Y, _ = data.load_split("train")
    idx = np.load(paths.idx_train_path())
    if cfg["subset_frac"] < 1.0:
        rng = np.random.default_rng(cfg["seed"])
        k = max(cfg["batch_size"], int(round(len(idx) * cfg["subset_frac"])))
        idx = np.sort(rng.choice(idx, size=min(k, len(idx)), replace=False))
    Xv, Yv, _ = data.load_split("val")
    eidx = np.load(paths.eval_idx_path("val"))
    xv, yv = np.asarray(Xv[eidx]), np.asarray(Yv[eidx])

    loader = torch.utils.data.DataLoader(
        data.DownscalingDataset(X, Y, idx), batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], drop_last=True, pin_memory=dev.type == "cuda",
        generator=torch.Generator().manual_seed(cfg["seed"]))

    model = build_model(residual=residual).to(dev)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)

    ckdir = paths.checkpoint_dir(model_name)
    ckdir.mkdir(parents=True, exist_ok=True)
    last, best_path = ckdir / "last.pt", ckdir / "best.pt"
    state = {"epoch": 0, "step": 0, "elapsed": 0.0, "best_val_crps": float("inf"),
             "history": [], "config": cfg}
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state.update({k: ck[k] for k in ("epoch", "step", "elapsed", "best_val_crps", "history")})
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
            if residual:
                with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
                    z_base = base_unet(x).float().clamp(0.0, 1.0)
                xc = torch.cat([data.to_diffusion_space(x), data.to_diffusion_space(z_base)], dim=1)
                x0 = y - z_base  # model-space residual in [-1, 1]
            else:
                xc = data.to_diffusion_space(x)
                x0 = data.to_diffusion_space(y)

            t = torch.randint(0, T, (x0.shape[0],), device=dev)
            eps = torch.randn_like(x0)
            sa = sqrt_ab[t][:, None, None, None]
            s1 = sqrt_1m[t][:, None, None, None]
            xt = sa * x0 + s1 * eps
            v_target = sa * eps - s1 * x0

            with torch.autocast(dev.type, enabled=amp):
                v_pred = model(torch.cat([xt, xc], dim=1), t).float()
                loss = F.mse_loss(v_pred, v_target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            _update_ema(ema_model, model, cfg["ema_decay"], state["step"])

            losses.append(loss.item())
            state["step"] += 1
            state["elapsed"] = time.time() - t0
            if state["elapsed"] >= budget or (cfg["max_steps"] and state["step"] >= cfg["max_steps"]):
                out_of_time = True
                break
            if time.time() - last_save >= every:
                _save(last, model, ema_model, opt, scaler, state)
                last_save = time.time()

        state["epoch"] += 1
        do_eval = (state["epoch"] % cfg["eval_every"] == 0
                   or state["epoch"] == cfg["max_epochs"] or out_of_time)
        val_crps = None
        if do_eval:
            pred = predict(ema_model, xv, cfg["n_members"], cfg["ddim_steps"], T,
                           cfg["predict_batch"], seed=cfg["seed"], base_unet=base_unet)
            val_crps = crps(pred, yv)
            if val_crps < state["best_val_crps"]:
                state["best_val_crps"] = val_crps
                _save(best_path, model, ema_model, opt, scaler, state)
        state["history"].append({"epoch": state["epoch"], "train_loss": float(np.mean(losses)),
                                 "val_crps": val_crps, "minutes": state["elapsed"] / 60})
        crps_str = f", val CRPS {val_crps:.4f} mm/h" if val_crps is not None else ""
        print(f"epoch {state['epoch']}: train v-mse {np.mean(losses):.5f}{crps_str}, "
              f"{state['elapsed'] / 60:.1f} min")
        _save(last, model, ema_model, opt, scaler, state)
        last_save = time.time()
    return state


def load_best(model_name: str = MODEL, residual: bool = False, device=None) -> UNetBackbone:
    dev = device or _device()
    ck = torch.load(paths.checkpoint_dir(model_name) / "best.pt", map_location=dev,
                    weights_only=False)
    is_res = residual or bool((ck.get("config") or {}).get("residual", False))
    model = build_model(residual=is_res).to(dev)
    model.load_state_dict(ck["ema"])
    return model


def write_preds(split: str, allow_test: bool = False, n_members: int = 10,
                ddim_steps: int = 50, timesteps: int = 1000, batch_size: int = 128,
                seed: int = 42, model_name: str = MODEL, residual: bool = False) -> np.ndarray:
    """Predict the split's eval subset with best.pt -> preds/{model}_{split}.npy (N, M, 64, 64) f16."""
    X, _, _ = data.load_split(split, allow_test=allow_test)
    eidx = np.load(paths.eval_idx_path(split))
    pred = predict(load_best(model_name, residual), np.asarray(X[eidx]), n_members, ddim_steps,
                   timesteps, batch_size, seed=seed)
    out = paths.preds_path(model_name, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, pred.astype(np.float16))
    print(f"wrote {out} {pred.shape}")
    return pred


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/diffusion.yaml")
    p.add_argument("--predict-only", choices=data.SPLITS, help="skip training")
    p.add_argument("--allow-test", action="store_true", help="Day 7 only")
    p.add_argument("--subset-frac", type=float, default=None, help="override subset_frac (e.g. 0.1)")
    a = p.parse_args()
    ov = {"subset_frac": a.subset_frac} if a.subset_frac is not None else {}
    cfg = load_config(a.config, **ov)
    if a.predict_only:
        write_preds(a.predict_only, a.allow_test, cfg["n_members"], cfg["ddim_steps"],
                    cfg["timesteps"], cfg["predict_batch"], cfg["seed"],
                    model_name=cfg["model"], residual=bool(cfg["residual"]))
        return
    state = train(cfg)
    print(f"best val CRPS {state['best_val_crps']:.4f} mm/h")
    write_preds("val", n_members=cfg["n_members"], ddim_steps=cfg["ddim_steps"],
                timesteps=cfg["timesteps"], batch_size=cfg["predict_batch"], seed=cfg["seed"],
                model_name=cfg["model"], residual=bool(cfg["residual"]))


if __name__ == "__main__":
    main()
# done
