"""Conditional GAN: noise-injected U-Net generator and spectral-normalized PatchGAN critic.

Entry point: PYTHONPATH=src python -m aml.gan --config configs/gan.yaml
Training resumes from checkpoints/gan/last.pt and writes val predictions and metrics.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from aml import data, metrics, paths
from aml.backbone import UNetBackbone

MODEL = "gan"
DEFAULTS = {
    "seed": 42,
    "amp": True,
    "batch_size": 8,
    "lr": 2e-4,
    "beta1": 0.0,
    "beta2": 0.9,
    "max_epochs": 30,
    "budget_hours": 3.0,
    "checkpoint_every_min": 15,
    "num_workers": 2,
    "max_steps": None,
    "predict_batch": 8,
    "n_members": 10,
    "collapse_samples": 4,
    "mean_l1_weight": 10.0,
    "critic_base_channels": 64,
}


def load_config(path=None, **overrides) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        with open(path) as f:
            cfg.update(yaml.safe_load(f) or {})
    cfg.update(overrides)
    return cfg


def build_generator(channels=(32, 64, 128, 256)) -> UNetBackbone:
    return UNetBackbone(in_ch=1, out_ch=1, channels=channels, noise_inject=True)


def build_critic(base_channels: int = 64) -> nn.Module:
    def conv(c_in, c_out, stride):
        return nn.utils.spectral_norm(
            nn.Conv2d(c_in, c_out, kernel_size=4, stride=stride, padding=1)
        )

    return nn.Sequential(
        conv(2, base_channels, 2),
        nn.LeakyReLU(0.2, inplace=True),
        conv(base_channels, base_channels * 2, 2),
        nn.LeakyReLU(0.2, inplace=True),
        conv(base_channels * 2, base_channels * 4, 2),
        nn.LeakyReLU(0.2, inplace=True),
        conv(base_channels * 4, base_channels * 8, 1),
        nn.LeakyReLU(0.2, inplace=True),
        nn.utils.spectral_norm(
            nn.Conv2d(base_channels * 8, 1, kernel_size=3, padding=1)
        ),
    )


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _critic_hinge_loss(real_scores, fake_scores):
    return F.relu(1.0 - real_scores).mean() + F.relu(1.0 + fake_scores).mean()


def _generator_objective(fake_scores, fake_members, target, mean_l1_weight):
    """Adversarial loss plus L1 from the mean of the generated members to the target."""
    fake_mean = fake_members.mean(dim=1)
    mean_l1 = F.l1_loss(fake_mean, target)
    return -fake_scores.mean() + mean_l1_weight * mean_l1


def _mean_wet_member_spread(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean ensemble standard deviation over wet truth pixels (mm/h)."""
    wet = truth >= data.WET_THRESH
    if not wet.any():
        raise ValueError("cannot measure member spread: validation truth has no wet pixels")
    return float(pred.std(axis=1)[wet].mean())


@torch.no_grad()
def predict(model, x_mmh: np.ndarray, n_members: int, batch_size: int = 8,
            seed: int = 42) -> np.ndarray:
    """Return stochastic members in mm/h with shape (B, n_members, 64, 64)."""
    x_mmh = np.asarray(x_mmh, dtype=np.float32)
    if x_mmh.ndim != 3 or x_mmh.shape[1:] != (64, 64):
        raise ValueError(f"expected x_mmh with shape (B, 64, 64), got {x_mmh.shape}")
    if n_members < 1:
        raise ValueError("n_members must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if len(x_mmh) == 0:
        return np.empty((0, n_members, 64, 64), dtype=np.float32)

    model.eval()
    dev = next(model.parameters()).device
    rng = torch.Generator(device=dev).manual_seed(seed)
    batches = []
    for i in range(0, len(x_mmh), batch_size):
        x = np.ascontiguousarray(x_mmh[i:i + batch_size])
        z = torch.from_numpy(data.to_model_space(x))[:, None].to(dev)
        members = []
        for _ in range(n_members):
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                zhat = model(z, generator=rng)
            members.append(data.from_model_space(torch.sigmoid(zhat.float()).cpu().numpy()[:, 0]))
        batches.append(np.stack(members, axis=1))
    return np.concatenate(batches, axis=0).astype(np.float32)


def _save(path, generator, critic, g_opt, d_opt, g_scaler, d_scaler, state):
    tmp = path.with_suffix(".tmp")
    torch.save({
        "generator": generator.state_dict(),
        "critic": critic.state_dict(),
        "g_opt": g_opt.state_dict(),
        "d_opt": d_opt.state_dict(),
        "g_scaler": g_scaler.state_dict(),
        "d_scaler": d_scaler.state_dict(),
        **state,
    }, tmp)
    tmp.replace(path)


def train(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = _device()
    amp = bool(cfg["amp"]) and dev.type == "cuda"

    X, Y, _ = data.load_split("train")
    idx = np.load(paths.idx_train_path())
    Xv, Yv, _ = data.load_split("val")
    eidx = np.load(paths.eval_idx_path("val"))
    xv, yv = np.asarray(Xv[eidx]), np.asarray(Yv[eidx])

    loader = torch.utils.data.DataLoader(
        data.DownscalingDataset(X, Y, idx),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=dev.type == "cuda",
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )

    generator = build_generator().to(dev)
    critic = build_critic(cfg["critic_base_channels"]).to(dev)
    betas = (cfg["beta1"], cfg["beta2"])
    g_opt = torch.optim.Adam(generator.parameters(), lr=cfg["lr"], betas=betas)
    d_opt = torch.optim.Adam(critic.parameters(), lr=cfg["lr"], betas=betas)
    g_scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    d_scaler = torch.amp.GradScaler(dev.type, enabled=amp)

    ckdir = paths.checkpoint_dir(MODEL)
    ckdir.mkdir(parents=True, exist_ok=True)
    last, best_path = ckdir / "last.pt", ckdir / "best.pt"
    state = {
        "epoch": 0,
        "step": 0,
        "elapsed": 0.0,
        "best_val_crps": float("inf"),
        "history": [],
        "config": cfg,
    }
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        generator.load_state_dict(ck["generator"])
        critic.load_state_dict(ck["critic"])
        g_opt.load_state_dict(ck["g_opt"])
        d_opt.load_state_dict(ck["d_opt"])
        g_scaler.load_state_dict(ck["g_scaler"])
        d_scaler.load_state_dict(ck["d_scaler"])
        state.update({k: ck[k] for k in ("epoch", "step", "elapsed", "best_val_crps", "history")})
        print(f"resumed from {last}: epoch {state['epoch']}, {state['elapsed'] / 60:.1f} min used")

    budget = cfg["budget_hours"] * 3600
    every = cfg["checkpoint_every_min"] * 60
    t0, last_save = time.time() - state["elapsed"], time.time()
    while state["epoch"] < cfg["max_epochs"] and state["elapsed"] < budget:
        if cfg["max_steps"] and state["step"] >= cfg["max_steps"]:
            break
        generator.train()
        critic.train()
        g_losses, d_losses = [], []
        out_of_time = False
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)

            with torch.autocast(dev.type, enabled=amp):
                d_fake = torch.sigmoid(generator(x)).detach()
                real_scores = critic(torch.cat((x, y), dim=1))
                fake_scores = critic(torch.cat((x, d_fake), dim=1))
                d_loss = _critic_hinge_loss(real_scores, fake_scores)
            d_opt.zero_grad(set_to_none=True)
            d_scaler.scale(d_loss).backward()
            d_scaler.step(d_opt)
            d_scaler.update()

            critic.requires_grad_(False)
            with torch.autocast(dev.type, enabled=amp):
                fake_members = torch.stack(
                    [torch.sigmoid(generator(x)) for _ in range(cfg["collapse_samples"])], dim=1
                )
                batch, samples, channels, height, width = fake_members.shape
                repeated_x = x[:, None].expand(-1, samples, -1, -1, -1)
                critic_input = torch.cat(
                    (repeated_x.reshape(batch * samples, 1, height, width),
                     fake_members.reshape(batch * samples, channels, height, width)),
                    dim=1,
                )
                g_loss = _generator_objective(
                    critic(critic_input), fake_members, y, cfg["mean_l1_weight"]
                )
            g_opt.zero_grad(set_to_none=True)
            g_scaler.scale(g_loss).backward()
            g_scaler.step(g_opt)
            g_scaler.update()
            critic.requires_grad_(True)

            g_losses.append(float(g_loss.detach()))
            d_losses.append(float(d_loss.detach()))
            state["step"] += 1
            state["elapsed"] = time.time() - t0
            if state["elapsed"] >= budget or (
                cfg["max_steps"] and state["step"] >= cfg["max_steps"]
            ):
                out_of_time = True
                break
            if time.time() - last_save >= every:
                _save(last, generator, critic, g_opt, d_opt, g_scaler, d_scaler, state)
                last_save = time.time()

        if not g_losses:
            _save(last, generator, critic, g_opt, d_opt, g_scaler, d_scaler, state)
            break

        val_pred = predict(generator, xv, cfg["n_members"], cfg["predict_batch"], cfg["seed"])
        val_crps = metrics.crps(val_pred, yv)
        val_spread = _mean_wet_member_spread(val_pred, yv)
        state["epoch"] += 1
        state["history"].append({
            "epoch": state["epoch"],
            "step": state["step"],
            "g_loss": float(np.mean(g_losses)),
            "d_loss": float(np.mean(d_losses)),
            "val_crps": val_crps,
            "val_wet_spread": val_spread,
            "minutes": state["elapsed"] / 60,
        })
        print(
            f"epoch {state['epoch']}: G {np.mean(g_losses):.4f}, "
            f"D {np.mean(d_losses):.4f}, val CRPS {val_crps:.4f} mm/h, "
            f"wet spread {val_spread:.4f} mm/h, "
            f"{state['elapsed'] / 60:.1f} min"
        )
        if val_crps < state["best_val_crps"]:
            state["best_val_crps"] = val_crps
            _save(best_path, generator, critic, g_opt, d_opt, g_scaler, d_scaler, state)
        _save(last, generator, critic, g_opt, d_opt, g_scaler, d_scaler, state)
        last_save = time.time()
        if out_of_time:
            break
    return state


def load_best(device=None) -> UNetBackbone:
    dev = device or _device()
    ck = torch.load(paths.checkpoint_dir(MODEL) / "best.pt", map_location=dev, weights_only=False)
    generator = build_generator().to(dev)
    generator.load_state_dict(ck["generator"])
    return generator


def write_preds(split: str, allow_test: bool = False, n_members: int = 10,
                batch_size: int = 8, seed: int = 42) -> np.ndarray:
    """Use best.pt to write preds/gan_{split}.npy in float16 mm/h."""
    X, _, _ = data.load_split(split, allow_test=allow_test)
    eidx = np.load(paths.eval_idx_path(split))
    pred = predict(load_best(), np.asarray(X[eidx]), n_members, batch_size, seed)
    out = paths.preds_path(MODEL, split)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, pred.astype(np.float16))
    print(f"wrote {out} {pred.shape}")
    return pred


def write_member_figure(split: str = "val", allow_test: bool = False) -> None:
    from aml import plots

    _, Y, _ = data.load_split(split, allow_test=allow_test)
    eidx = np.load(paths.eval_idx_path(split))
    truth = np.asarray(Y[eidx], dtype=np.float32)
    pred = np.load(paths.preds_path(MODEL, split)).astype(np.float32)
    if len(pred) != len(truth):
        raise ValueError(f"preds have {len(pred)} hours, eval subset has {len(truth)}")
    pick = int(np.argmax(truth.mean(axis=(1, 2))))
    out = paths.figures_dir() / f"gan_{split}_members.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plots.plot_members(pred[pick], truth[pick], out)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gan.yaml")
    parser.add_argument("--predict-only", choices=data.SPLITS)
    parser.add_argument("--allow-test", action="store_true", help="Day 7 only")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.predict_only:
        write_preds(args.predict_only, args.allow_test, cfg["n_members"],
                    cfg["predict_batch"], cfg["seed"])
        from aml.eval import evaluate
        evaluate(MODEL, args.predict_only, args.allow_test)
        write_member_figure(args.predict_only, args.allow_test)
        return

    state = train(cfg)
    print(f"best val CRPS {state['best_val_crps']:.4f} mm/h")
    write_preds("val", n_members=cfg["n_members"], batch_size=cfg["predict_batch"],
                seed=cfg["seed"])
    from aml.eval import evaluate
    evaluate(MODEL, "val")
    write_member_figure("val")


if __name__ == "__main__":
    main()
# done
