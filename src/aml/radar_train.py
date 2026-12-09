"""T4 Phase 2: masked training, inference, evaluation, and plotting on 4 km radar (128 x 128).

Owner: T4.

Trains the shared UNetBackbone on the 4 km RRBF-KMA radar splits (2016-2021 train, 2022 val;
2023 test locked until Day 7) with masked loss and masked metrics. Never writes to `data/`
and never imports another model module.

Examples:
    PYTHONPATH=src python -m aml.radar_train --build-splits
    PYTHONPATH=src python -m aml.radar_train --eval-model radar_bilinear --split val
    PYTHONPATH=src python -m aml.radar_train --config configs/radar_unet.yaml
    PYTHONPATH=src python -m aml.radar_train --config configs/radar_diffusion.yaml
    PYTHONPATH=src python -m aml.radar_train --plot --split val
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from aml import data, paths, radar
from aml.backbone import UNetBackbone

UNET_DEFAULTS = {
    "model": "radar_unet",
    "kind": "unet",
    "seed": 42,
    "amp": True,
    "batch_size": 16,
    "lr": 2e-4,
    "weight_decay": 1e-4,
    "max_epochs": 25,
    "budget_hours": 1.0,
    "checkpoint_every_min": 15,
    "num_workers": 2,
    "max_steps": None,
    "predict_batch": 64,
    "subset_frac": 1.0,
}

DIFFUSION_DEFAULTS = {
    "model": "radar_diffusion",
    "kind": "diffusion",
    "seed": 42,
    "amp": True,
    "batch_size": 16,
    "lr": 2e-4,
    "weight_decay": 1e-4,
    "max_epochs": 40,
    "budget_hours": 5.0,
    "checkpoint_every_min": 15,
    "num_workers": 2,
    "max_steps": None,
    "predict_batch": 64,
    "timesteps": 1000,
    "ddim_steps": 50,
    "ema_decay": 0.999,
    "n_members": 10,
    "eval_every": 4,
    "val_eval_hours": 200,  # fast intermediate CRPS check; full eval_idx_val scored at end
    "subset_frac": 1.0,
}


def load_config(path=None, **overrides) -> dict:
    raw = {}
    if path:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    kind = overrides.get("kind") or raw.get("kind")
    if kind is None:
        mname = str(overrides.get("model") or raw.get("model", "")).lower()
        kind = "diffusion" if "diff" in mname else "unet"
    cfg = dict(DIFFUSION_DEFAULTS if kind == "diffusion" else UNET_DEFAULTS)
    cfg.update(raw)
    cfg.update(overrides)
    return cfg


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(kind: str) -> UNetBackbone:
    if kind == "unet":
        return UNetBackbone(in_ch=1, out_ch=1, time_embed=False)
    if kind == "diffusion":
        return UNetBackbone(in_ch=2, out_ch=1, time_embed=True)
    raise ValueError(f"unknown radar model kind {kind!r}")


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error computed strictly over valid radar pixels (mask == 1)."""
    w = mask.to(pred.dtype)
    return (((pred - target) ** 2) * w).sum() / w.sum().clamp_min(1.0)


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


def _save_ckpt(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ------------------------------------------------------------------ inference

@torch.no_grad()
def ddim_sample(model, x_cond_u: torch.Tensor, ddim_steps: int = 50,
                timesteps: int = 1000, generator=None) -> torch.Tensor:
    """Sample target u in [-1, 1] given condition x_cond_u (B, 1, H, W) via DDIM (eta=0)."""
    dev = x_cond_u.device
    sqrt_ab, sqrt_1m = cosine_schedule(timesteps)
    sqrt_ab, sqrt_1m = sqrt_ab.to(dev), sqrt_1m.to(dev)
    steps = np.linspace(timesteps - 1, 0, ddim_steps, dtype=int)

    x_t = torch.randn(x_cond_u.shape, device=dev, dtype=torch.float32, generator=generator)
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
def predict_unet(model: UNetBackbone, x_mmh: np.ndarray, n_members: int = 1,
                 batch_size: int = 64) -> np.ndarray:
    """x_mmh: (B, H, W) mm/h -> (B, n_members, H, W) mm/h, float32, >= 0."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(x_mmh), batch_size):
        x = np.asarray(x_mmh[i:i + batch_size], dtype=np.float32)
        z = torch.from_numpy(radar.to_model_space(x))[:, None].to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            zhat = model(z)
        out.append(radar.from_model_space(zhat.float().cpu().numpy()[:, 0]))
    y = np.concatenate(out, axis=0).astype(np.float32)
    return np.repeat(y[:, None], n_members, axis=1)


@torch.no_grad()
def predict_diffusion(model: UNetBackbone, x_mmh: np.ndarray, n_members: int = 10,
                      ddim_steps: int = 50, timesteps: int = 1000,
                      batch_size: int = 64, seed: int | None = None) -> np.ndarray:
    """x_mmh: (B, H, W) mm/h -> (B, n_members, H, W) mm/h, float32, >= 0."""
    model.eval()
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed) if seed is not None else None
    n, h, w = x_mmh.shape
    x_u_all = radar.to_diffusion_space(radar.to_model_space(np.asarray(x_mmh, dtype=np.float32)))
    x_rep = np.repeat(x_u_all, n_members, axis=0)
    out = []
    for i in range(0, len(x_rep), batch_size):
        xc = torch.from_numpy(x_rep[i:i + batch_size])[:, None].to(dev)
        u = ddim_sample(model, xc, ddim_steps=ddim_steps, timesteps=timesteps, generator=gen)
        z = radar.from_diffusion_space(u.cpu().numpy()[:, 0])
        out.append(radar.from_model_space(z))
    y = np.concatenate(out, axis=0).astype(np.float32)
    return y.reshape(n, n_members, h, w)


def predict(model: UNetBackbone, x_mmh: np.ndarray, n_members: int = 1, **kwargs) -> np.ndarray:
    """Contract predict() signature for both radar U-Net and radar Diffusion models."""
    if getattr(model, "time_embed", False):
        return predict_diffusion(model, x_mmh, n_members=n_members, **kwargs)
    return predict_unet(model, x_mmh, n_members=n_members, **kwargs)


# ------------------------------------------------------------------- training

def _load_train_indices(cfg: dict) -> np.ndarray:
    idx = np.load(radar.idx_train_path())
    frac = float(cfg.get("subset_frac", 1.0))
    if frac < 1.0:
        rng = np.random.default_rng(cfg["seed"])
        k = max(int(cfg["batch_size"]), int(round(len(idx) * frac)))
        idx = np.sort(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return idx


def train_unet(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = _device()
    amp = bool(cfg["amp"]) and dev.type == "cuda"
    model_name = cfg["model"]

    X, Y, M, _ = radar.load_radar_split("train")
    idx = _load_train_indices(cfg)
    Xv, Yv, Mv, _ = radar.load_radar_split("val")
    eidx = np.load(radar.eval_idx_path("val"))
    xv, yv, mv = np.asarray(Xv[eidx]), np.asarray(Yv[eidx]), np.asarray(Mv[eidx])

    loader = torch.utils.data.DataLoader(
        radar.RadarDataset(X, Y, M, idx),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        drop_last=len(idx) >= cfg["batch_size"],
        pin_memory=dev.type == "cuda",
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )

    model = build_model("unet").to(dev)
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
        print(f"resumed {model_name} from {last}: epoch {state['epoch']}, {state['elapsed'] / 60:.1f} min used")

    budget = cfg["budget_hours"] * 3600
    every = cfg["checkpoint_every_min"] * 60
    t0, last_save = time.time() - state["elapsed"], time.time()
    out_of_time = False

    def _payload():
        return {"model": model.state_dict(), "opt": opt.state_dict(),
                "scaler": scaler.state_dict(), **state}

    while state["epoch"] < cfg["max_epochs"] and not out_of_time:
        model.train()
        losses = []
        for x, y, m in loader:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            m = m.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=amp):
                loss = masked_mse(model(x).float(), y, m)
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
            if time.time() - last_save >= every:
                _save_ckpt(last, _payload())
                last_save = time.time()

        pred_v = predict_unet(model, xv, n_members=1, batch_size=cfg["predict_batch"])
        val_mae = radar.masked_mae(pred_v, yv, mv)
        state["epoch"] += 1
        state["history"].append({
            "epoch": state["epoch"],
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            "val_mae": val_mae,
            "minutes": state["elapsed"] / 60,
        })
        print(
            f"[{model_name}] epoch {state['epoch']}: train masked-mse {np.mean(losses):.5f}, "
            f"val masked-MAE {val_mae:.4f} mm/h, {state['elapsed'] / 60:.1f} min",
            flush=True,
        )
        if val_mae < state["best_val_mae"]:
            state["best_val_mae"] = val_mae
            _save_ckpt(best_path, _payload())
        _save_ckpt(last, _payload())
        last_save = time.time()
    return state


def train_diffusion(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = _device()
    amp = bool(cfg["amp"]) and dev.type == "cuda"
    model_name = cfg["model"]
    T = int(cfg["timesteps"])
    sqrt_ab, sqrt_1m = cosine_schedule(T)
    sqrt_ab, sqrt_1m = sqrt_ab.to(dev), sqrt_1m.to(dev)

    X, Y, M, _ = radar.load_radar_split("train")
    idx = _load_train_indices(cfg)
    Xv, Yv, Mv, _ = radar.load_radar_split("val")
    eidx = np.load(radar.eval_idx_path("val"))
    val_k = int(cfg.get("val_eval_hours") or len(eidx))
    if val_k < len(eidx):
        rng = np.random.default_rng(cfg["seed"])
        sub_eidx = np.sort(rng.choice(eidx, size=val_k, replace=False))
    else:
        sub_eidx = eidx
    xv, yv, mv = np.asarray(Xv[sub_eidx]), np.asarray(Yv[sub_eidx]), np.asarray(Mv[sub_eidx])

    loader = torch.utils.data.DataLoader(
        radar.RadarDataset(X, Y, M, idx),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        drop_last=len(idx) >= cfg["batch_size"],
        pin_memory=dev.type == "cuda",
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )

    model = build_model("diffusion").to(dev)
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
        print(f"resumed {model_name} from {last}: epoch {state['epoch']}, {state['elapsed'] / 60:.1f} min used")

    budget = cfg["budget_hours"] * 3600
    every = cfg["checkpoint_every_min"] * 60
    t0, last_save = time.time() - state["elapsed"], time.time()
    out_of_time = False

    def _payload():
        return {"model": model.state_dict(), "ema": ema_model.state_dict(),
                "opt": opt.state_dict(), "scaler": scaler.state_dict(), **state}

    while state["epoch"] < cfg["max_epochs"] and not out_of_time:
        model.train()
        losses = []
        for x, y, m in loader:
            xc = radar.to_diffusion_space(x.to(dev, non_blocking=True))
            x0 = radar.to_diffusion_space(y.to(dev, non_blocking=True))
            mb = m.to(dev, non_blocking=True)
            t = torch.randint(0, T, (x0.shape[0],), device=dev)
            eps = torch.randn_like(x0)
            sa = sqrt_ab[t][:, None, None, None]
            s1 = sqrt_1m[t][:, None, None, None]
            xt = sa * x0 + s1 * eps
            v_target = sa * eps - s1 * x0

            with torch.autocast(dev.type, enabled=amp):
                v_pred = model(torch.cat([xt, xc], dim=1), t).float()
                loss = masked_mse(v_pred, v_target, mb)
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
                _save_ckpt(last, _payload())
                last_save = time.time()

        state["epoch"] += 1
        do_eval = (
            state["epoch"] % cfg["eval_every"] == 0
            or state["epoch"] == cfg["max_epochs"]
            or out_of_time
        )
        val_crps = None
        if do_eval:
            pred_v = predict_diffusion(
                ema_model, xv, n_members=cfg["n_members"], ddim_steps=cfg["ddim_steps"],
                timesteps=T, batch_size=cfg["predict_batch"], seed=cfg["seed"],
            )
            val_crps = radar.masked_crps(pred_v, yv, mv)
            if val_crps < state["best_val_crps"]:
                state["best_val_crps"] = val_crps
                _save_ckpt(best_path, _payload())

        state["history"].append({
            "epoch": state["epoch"],
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            "val_crps": val_crps,
            "minutes": state["elapsed"] / 60,
        })
        crps_str = f", val masked-CRPS {val_crps:.4f} mm/h ({len(sub_eidx)} h)" if val_crps is not None else ""
        print(
            f"[{model_name}] epoch {state['epoch']}: train masked v-mse {np.mean(losses):.5f}"
            f"{crps_str}, {state['elapsed'] / 60:.1f} min",
            flush=True,
        )
        _save_ckpt(last, _payload())
        last_save = time.time()
    return state


def train(cfg: dict) -> dict:
    return train_diffusion(cfg) if cfg["kind"] == "diffusion" else train_unet(cfg)


# ------------------------------------------------------- predictions & scoring

def load_best(model_name: str, device=None) -> tuple[UNetBackbone, dict]:
    dev = device or _device()
    ck = torch.load(paths.checkpoint_dir(model_name) / "best.pt", map_location=dev, weights_only=False)
    cfg = ck.get("config", {})
    kind = cfg.get("kind") or ("diffusion" if "ema" in ck else "unet")
    model = build_model(kind).to(dev)
    weights = ck["ema"] if (kind == "diffusion" and "ema" in ck) else ck["model"]
    model.load_state_dict(weights)
    return model, cfg


def write_radar_bilinear_preds(split: str, allow_test: bool = False) -> np.ndarray:
    """Write bilinear ERA5 on the 4 km radar grid -> preds/radar_bilinear_{split}.npy."""
    X, _, _, _ = radar.load_radar_split(split, allow_test=allow_test)
    eidx = np.load(radar.eval_idx_path(split))
    pred = np.clip(np.asarray(X[eidx], dtype=np.float32), 0.0, data.MAX_MMH)[:, None]
    out = paths.preds_path("radar_bilinear", split)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, pred.astype(np.float16))
    print(f"wrote {out} {pred.shape}")
    return pred


def write_preds(cfg: dict, split: str = "val", allow_test: bool = False) -> np.ndarray:
    """Write full eval-subset predictions from best.pt -> preds/{model}_{split}.npy (f16)."""
    model_name = cfg["model"]
    X, _, _, _ = radar.load_radar_split(split, allow_test=allow_test)
    eidx = np.load(radar.eval_idx_path(split))
    model, ck_cfg = load_best(model_name)
    merged = {**ck_cfg, **cfg}
    x_eval = np.asarray(X[eidx], dtype=np.float32)

    if merged["kind"] == "diffusion":
        pred = predict_diffusion(
            model, x_eval,
            n_members=int(merged["n_members"]),
            ddim_steps=int(merged["ddim_steps"]),
            timesteps=int(merged["timesteps"]),
            batch_size=int(merged["predict_batch"]),
            seed=int(merged["seed"]),
        )
    else:
        pred = predict_unet(model, x_eval, n_members=1, batch_size=int(merged["predict_batch"]))

    out = paths.preds_path(model_name, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, pred.astype(np.float16))
    print(f"wrote {out} {pred.shape}")
    return pred


def evaluate_radar(model_name: str, split: str = "val", allow_test: bool = False) -> dict:
    """Score preds/{model_name}_{split}.npy with masked radar metrics -> metrics/{model_name}_{split}.json."""
    if model_name == "radar_bilinear":
        write_radar_bilinear_preds(split, allow_test=allow_test)
    _, Y, M, _ = radar.load_radar_split(split, allow_test=allow_test)
    eidx = np.load(radar.eval_idx_path(split))
    pred = np.load(paths.preds_path(model_name, split), mmap_mode="r")
    if len(pred) != len(eidx):
        raise ValueError(f"preds have {len(pred)} hours, eval subset has {len(eidx)}")
    ckpt = None if model_name == "radar_bilinear" else f"checkpoints/{model_name}/best.pt"
    result = radar.compute_radar_metrics(
        pred, np.asarray(Y[eidx], dtype=np.float32), np.asarray(M[eidx], dtype=bool),
        model=model_name, split=split, checkpoint=ckpt,
    )
    out = paths.metrics_path(model_name, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out}")
    print(json.dumps({k: result[k] for k in ("model", "split", "n_hours", "n_members", "all", "wet")}, indent=2))
    return result


# --------------------------------------------------------- comparison figures

def plot_radar_panels(split: str = "val", allow_test: bool = False,
                      out_path: Path | None = None) -> Path:
    """Save 3-hour comparison figure of ERA5, available radar models, and 4 km RRBF-KMA truth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, Y, M, t = radar.load_radar_split(split, allow_test=allow_test)
    eidx = np.load(radar.eval_idx_path(split))
    xe = np.asarray(X[eidx], dtype=np.float32)
    ye = np.asarray(Y[eidx], dtype=np.float32)
    me = np.asarray(M[eidx], dtype=bool)
    te = t[eidx]

    # Pick 3 diverse wet hours (moderate, heavy, extreme) by 99th-percentile radar rainfall
    p99 = np.array([np.percentile(ye[i][me[i]], 99) if me[i].any() else 0.0 for i in range(len(ye))])
    order = np.argsort(p99)
    n = len(order)
    if n >= 3:
        picks = [int(order[int(0.55 * (n - 1))]), int(order[int(0.85 * (n - 1))]), int(order[-1])]
    else:
        picks = list(range(n))

    unet_p = paths.preds_path("radar_unet", split)
    diff_p = paths.preds_path("radar_diffusion", split)
    unet_arr = np.load(unet_p, mmap_mode="r") if unet_p.exists() else None
    diff_arr = np.load(diff_p, mmap_mode="r") if diff_p.exists() else None

    columns: list[tuple[str, str]] = [("ERA5 (4 km)", "era5")]
    if unet_arr is not None:
        columns.append(("U-Net (4 km)", "unet"))
    if diff_arr is not None:
        columns.extend([
            ("Diffusion mean", "diff_mean"),
            ("Diffusion member 1", "diff_m0"),
            ("Diffusion spread", "diff_std"),
        ])
    columns.append(("RRBF-KMA 4 km truth", "truth"))

    lat = lon = None
    if radar.grid_cache_path().exists():
        spec = radar.load_crop_spec()
        if spec.lat.shape == ye.shape[1:]:
            lat, lon = spec.lat, spec.lon

    cmap = plt.get_cmap("turbo").with_extremes(bad="#d9d9d9")
    ncols, nrows = len(columns), len(picks)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.2 * nrows),
                             squeeze=False, constrained_layout=True)

    for r, idx_i in enumerate(picks):
        mi = me[idx_i]
        yi = np.where(mi, ye[idx_i], np.nan)
        vmax = max(10.0, float(np.nanpercentile(yi, 99.5)) if np.isfinite(yi).any() else 10.0)
        ts_str = str(te[idx_i])[:16]

        for c, (title, tag) in enumerate(columns):
            ax = axes[r, c]
            is_spread = tag == "diff_std"
            if tag == "era5":
                field = xe[idx_i]
            elif tag == "unet":
                field = np.where(mi, np.asarray(unet_arr[idx_i, 0], dtype=np.float32), np.nan)
            elif tag == "diff_mean":
                field = np.where(mi, np.asarray(diff_arr[idx_i], dtype=np.float32).mean(axis=0), np.nan)
            elif tag == "diff_m0":
                field = np.where(mi, np.asarray(diff_arr[idx_i, 0], dtype=np.float32), np.nan)
            elif tag == "diff_std":
                field = np.where(mi, np.asarray(diff_arr[idx_i], dtype=np.float32).std(axis=0), np.nan)
            else:
                field = yi

            cm = "magma" if is_spread else cmap
            hi = max(2.0, float(np.nanpercentile(field, 99.5))) if (is_spread and np.isfinite(field).any()) else vmax
            if lat is not None and lon is not None:
                im = ax.pcolormesh(lon, lat, field, shading="auto", cmap=cm, vmin=0.0, vmax=hi)
            else:
                im = ax.imshow(field, origin="lower", cmap=cm, vmin=0.0, vmax=hi)
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{ts_str} UTC", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == ncols - 1 or is_spread:
                fig.colorbar(im, ax=ax, shrink=0.82, label="mm/h")

    fig.suptitle(f"T4 4 km Radar Downscaling Comparison ({split} split)", fontsize=12)
    out = Path(out_path) if out_path is not None else (paths.figures_dir() / f"t4_radar_{split}_panels.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def plot_radar_spectra(split: str = "val", out_path: Path | None = None) -> Path:
    """Plot radially averaged 4 km power spectrum across all scored radar models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [
        ("radar_bilinear", "Bilinear ERA5", "#7f7f7f", "--"),
        ("radar_unet", "U-Net (4 km)", "#1f77b4", "-."),
        ("radar_diffusion", "Diffusion (4 km)", "#d62728", "-"),
    ]
    loaded = []
    for name, label, color, ls in models:
        mp = paths.metrics_path(name, split)
        if mp.exists():
            loaded.append((label, color, ls, json.loads(mp.read_text())))
    if not loaded:
        raise FileNotFoundError(f"no metrics/radar_*_{split}.json files found to plot spectra")

    fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)
    ref_spec = loaded[0][3]["spectrum"]
    k = np.asarray(ref_spec["wavenumber"], dtype=float)
    ax.loglog(k, ref_spec["power_true"], color="black", lw=2.2, label="RRBF-KMA 4 km truth")
    for label, color, ls, res in loaded:
        sp = res["spectrum"]
        ax.loglog(sp["wavenumber"], sp["power_pred"], color=color, ls=ls, lw=1.8, label=label)

    ax.set_xlabel("Wavenumber k (cycles / 512 km domain; wavelength = 512/k km)")
    ax.set_ylabel("Radially averaged power")
    ax.set_title(f"T4 4 km Radar Power Spectrum ({split})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    out = Path(out_path) if out_path is not None else (paths.figures_dir() / f"t4_radar_{split}_spectra.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")
    return out


# ------------------------------------------------------------------------ CLI

def main() -> None:
    p = argparse.ArgumentParser(description="T4 Phase 2: 4 km masked radar training & evaluation.")
    p.add_argument("--build-splits", action="store_true", help="Build radar/splits/*.npy from monthly .npz.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing radar splits.")
    p.add_argument("--config", default=None, help="YAML config (configs/radar_unet.yaml or radar_diffusion.yaml).")
    p.add_argument("--predict-only", choices=data.SPLITS, default=None, help="Skip training and write preds.")
    p.add_argument("--eval-model", default=None, help="Score preds/{model}_{split}.npy (e.g. radar_bilinear).")
    p.add_argument("--split", default="val", choices=data.SPLITS, help="Split for --eval-model / --plot.")
    p.add_argument("--allow-test", action="store_true", help="Day 7 only: unlock 2023 radar test split.")
    p.add_argument("--subset-frac", type=float, default=None, help="Optional training subset fraction override.")
    p.add_argument("--plot", action="store_true", help="Write radar comparison panels and spectra figures.")
    a = p.parse_args()

    if a.build_splits:
        rep = radar.build_radar_splits(overwrite=a.overwrite)
        print(json.dumps(rep, indent=2))
        return

    if a.eval_model:
        evaluate_radar(a.eval_model, split=a.split, allow_test=a.allow_test)
        if not a.plot:
            return

    if a.config:
        ov = {"subset_frac": a.subset_frac} if a.subset_frac is not None else {}
        cfg = load_config(a.config, **ov)
        if a.predict_only:
            write_preds(cfg, split=a.predict_only, allow_test=a.allow_test)
            evaluate_radar(cfg["model"], split=a.predict_only, allow_test=a.allow_test)
            return
        state = train(cfg)
        metric_k = "best_val_crps" if cfg["kind"] == "diffusion" else "best_val_mae"
        print(f"[{cfg['model']}] finished training; {metric_k} = {state[metric_k]:.4f} mm/h")
        write_preds(cfg, split="val")
        evaluate_radar(cfg["model"], split="val")

    if a.plot:
        plot_radar_panels(split=a.split, allow_test=a.allow_test)
        plot_radar_spectra(split=a.split)


if __name__ == "__main__":
    main()
# done
