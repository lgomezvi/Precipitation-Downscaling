"""Generate the self-contained T7 submission notebook: notebooks/final.ipynb.

Copies every module in src/aml/ and every YAML in configs/ into %%writefile cells so
a fresh Google Colab T4 runtime can run top-to-bottom without cloning GitHub.
With TRAIN = False (default), loads frozen checkpoints from Google Drive and completes
in under 30 minutes on a T4 GPU with all tables and figures inline.

Usage:
    python3 scripts/build_final_notebook.py
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MODULES = [
    "src/aml/__init__.py",
    "src/aml/paths.py",
    "src/aml/data.py",
    "src/aml/backbone.py",
    "src/aml/terrain.py",
    "src/aml/metrics.py",
    "src/aml/unet.py",
    "src/aml/diffusion.py",
    "src/aml/gan.py",
    "src/aml/eval.py",
    "src/aml/plots.py",
    "src/aml/radar.py",
    "src/aml/radar_train.py",
    "src/aml/flood.py",
]

CONFIGS = [
    "configs/unet.yaml",
    "configs/unet_terrain.yaml",
    "configs/diffusion.yaml",
    "configs/diffusion_residual.yaml",
    "configs/gan.yaml",
    "configs/radar_unet.yaml",
    "configs/radar_diffusion.yaml",
]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def writefile_cell(rel_path: str) -> dict:
    body = (REPO / rel_path).read_text(encoding="utf-8")
    return code(f"%%writefile {rel_path}\n{body}")


def build_notebook() -> dict:
    cells = [
        md(
            "# Generative Precipitation Downscaling over South Korea\n"
            "**DATA303 Advanced Machine Learning — Final Submission Notebook (T7)**  \n"
            "**Team:** Laura Gomez Villalba, Ahmed Ibrahim, Matheo\n\n"
            "This notebook is **100% self-contained**: every Python module (`src/aml/*.py`) and config "
            "(`configs/*.yaml`) is written locally via `%%writefile` cells, requiring no GitHub clone.\n\n"
            "### Goal\n"
            "Downscale coarse hourly **ERA5** precipitation (0.25°, ~25 km) over South Korea "
            "(33.0°–39.3°N, 124.5°–130.8°E) to high-resolution **PARDIG-NRT** (0.1°, ~10 km, 64×64) "
            "and **RRBF-KMA gauge-merged radar** (4 km, 128×128) using a shared ~7.1M-parameter U-Net "
            "backbone across deterministic (U-Net, U-Net+terrain) and generative (Conditional GAN, "
            "Direct DDPM, CorrDiff-style Residual DDPM, and a 20-member Mixed Ensemble) models.\n\n"
            "### Runtime Instructions (Google Colab)\n"
            "1. Select **Runtime → Change runtime type → T4 GPU**.\n"
            "2. Ensure the shared `aml/` folder is in your Google Drive at `/content/drive/MyDrive/aml/` "
            "(via shortcut to the team folder).\n"
            "3. Keep `TRAIN = False` (default) to load frozen checkpoints from Drive and run top-to-bottom "
            "in **< 30 minutes** on a T4 GPU (set `RUN_INFERENCE = False` for a ~2-minute fast dry run "
            "that reuses the saved `preds/*_test.npy` on Drive).\n"
            "4. Run **Runtime → Run all**."
        ),
        md("## 1. Setup, Configuration & Google Drive Mount"),
        code(
            "# Master switches (keep TRAIN = False for grading / fresh-runtime verification)\n"
            "TRAIN = False          # True retrains all models (multi-hour); False loads frozen best.pt from Drive\n"
            "RUN_INFERENCE = True   # True (~15 min on T4): regenerates test preds from checkpoints; False (~2 min): reuses saved preds\n\n"
            "import os, sys, time\n"
            "t_notebook_start = time.time()\n\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n\n"
            "os.makedirs('src/aml', exist_ok=True)\n"
            "os.makedirs('configs', exist_ok=True)\n"
            "if os.path.abspath('src') not in sys.path:\n"
            "    sys.path.insert(0, os.path.abspath('src'))\n"
            "os.environ['PYTHONPATH'] = os.path.abspath('src')\n"
            "os.environ.setdefault('AML_ROOT', '/content/drive/MyDrive/aml')\n\n"
            "!pip install -q PyYAML netCDF4\n"
            "import torch\n"
            "print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())\n"
            "if torch.cuda.is_available():\n"
            "    print('GPU:', torch.cuda.get_device_name(0))\n"
            "print('AML_ROOT:', os.environ['AML_ROOT'])"
        ),
        md(
            "## 2. Self-Contained Codebase (`%%writefile`)\n"
            "All `src/aml/` modules and `configs/` YAML files are written verbatim below. "
            "All three model families share the exact same `UNetBackbone` (~7.1M parameters) in `src/aml/backbone.py` "
            "so performance differences come strictly from the training objective."
        ),
    ]

    for rel in MODULES:
        cells.append(writefile_cell(rel))

    cells.append(md("### Model Configurations (`configs/*.yaml`)"))
    for rel in CONFIGS:
        cells.append(writefile_cell(rel))

    cells.extend([
        md(
            "## 3. Dataset & Frozen Contract Verification\n"
            "Verifies the frozen splits on Drive (Train: 2016–2021, Val: 2022, Test: 2023), "
            "the 64×64 grid contract, and that all frozen checkpoints exist."
        ),
        code(
            "import numpy as np\n"
            "from aml import data, paths\n"
            "from aml.backbone import UNetBackbone, count_params\n\n"
            "print(f'Shared UNetBackbone parameters: {count_params(UNetBackbone()):,}')\n"
            "for split in ('train', 'val', 'test'):\n"
            "    X, Y, t = data.load_split(split, allow_test=(split == 'test'))\n"
            "    wet_n = int(data.is_wet(Y).sum())\n"
            "    extra = ''\n"
            "    if split == 'train':\n"
            "        extra = f', idx_train={len(np.load(paths.idx_train_path()))}'\n"
            "    else:\n"
            "        extra = f', eval_idx={len(np.load(paths.eval_idx_path(split)))}'\n"
            "    print(f'{split:<5}: shape={X.shape}, {str(t[0])[:13]}..{str(t[-1])[:13]}, wet={wet_n}{extra}')\n\n"
            "expected_ckpts = ['unet', 'unet_terrain', 'gan', 'diffusion', 'diffusion_residual', 'radar_unet', 'radar_diffusion']\n"
            "for m in expected_ckpts:\n"
            "    p = paths.checkpoint_dir(m) / 'best.pt'\n"
            "    print(f'  checkpoint {m:<20}: {\"OK\" if p.exists() else \"MISSING\"} ({p})')"
        ),
        md(
            "## 4. Training (`TRAIN = True`) or Frozen Checkpoint Inference & Scoring (`TRAIN = False`)\n"
            "- When `TRAIN = True`, retrains every model (resuming from `last.pt` if present).\n"
            "- When `TRAIN = False` (default), loads the frozen `best.pt` checkpoints from Drive and "
            "evaluates every model on the held-out **2023 test set** (`eval_idx_test.npy`, 1,062 hours = "
            "1,000 wet hours + July 13–16 Chungcheong flood days) and the **4 km RRBF-KMA radar 2023 test set** (1,037 hours)."
        ),
        code(
            "import subprocess\n"
            "from aml import paths\n\n"
            "def run_cmd(cmd: str) -> None:\n"
            "    print(f'\\n>>> {cmd}')\n"
            "    subprocess.run(cmd, shell=True, check=True)\n\n"
            "if TRAIN:\n"
            "    run_cmd('PYTHONPATH=src python -m aml.unet --config configs/unet.yaml')\n"
            "    run_cmd('PYTHONPATH=src python -m aml.unet --config configs/unet_terrain.yaml')\n"
            "    run_cmd('PYTHONPATH=src python -m aml.gan --config configs/gan.yaml')\n"
            "    run_cmd('PYTHONPATH=src python -m aml.diffusion --config configs/diffusion.yaml')\n"
            "    run_cmd('PYTHONPATH=src python -m aml.diffusion --config configs/diffusion_residual.yaml')\n"
            "    run_cmd('PYTHONPATH=src python -m aml.radar_train --config configs/radar_unet.yaml')\n"
            "    run_cmd('PYTHONPATH=src python -m aml.radar_train --config configs/radar_diffusion.yaml')\n\n"
            "t_inf = time.time()\n"
            "# 1) PARDIG 10 km models on 2023 test\n"
            "run_cmd('PYTHONPATH=src python -m aml.eval --model bilinear --split test --allow-test')\n"
            "for m, cfg in [\n"
            "    ('unet', 'configs/unet.yaml'),\n"
            "    ('unet_terrain', 'configs/unet_terrain.yaml'),\n"
            "]:\n"
            "    if RUN_INFERENCE or not paths.preds_path(m, 'test').exists():\n"
            "        run_cmd(f'PYTHONPATH=src python -m aml.unet --config {cfg} --predict-only test --allow-test')\n"
            "    run_cmd(f'PYTHONPATH=src python -m aml.eval --model {m} --split test --allow-test')\n\n"
            "if RUN_INFERENCE or not paths.preds_path('gan', 'test').exists():\n"
            "    run_cmd('PYTHONPATH=src python -m aml.gan --config configs/gan.yaml --predict-only test --allow-test')\n"
            "else:\n"
            "    run_cmd('PYTHONPATH=src python -m aml.eval --model gan --split test --allow-test')\n\n"
            "for m, cfg in [\n"
            "    ('diffusion', 'configs/diffusion.yaml'),\n"
            "    ('diffusion_residual', 'configs/diffusion_residual.yaml'),\n"
            "]:\n"
            "    if RUN_INFERENCE or not paths.preds_path(m, 'test').exists():\n"
            "        run_cmd(f'PYTHONPATH=src python -m aml.diffusion --config {cfg} --predict-only test --allow-test')\n"
            "    run_cmd(f'PYTHONPATH=src python -m aml.eval --model {m} --split test --allow-test')\n\n"
            "run_cmd('PYTHONPATH=src python -m aml.eval --model mixed --split test --allow-test')\n"
            "run_cmd('PYTHONPATH=src python -m aml.plots --calibration --split test')\n\n"
            "# 2) T4 4 km RRBF-KMA Radar models on 2023 test\n"
            "run_cmd('PYTHONPATH=src python -m aml.radar_train --eval-model radar_bilinear --split test --allow-test')\n"
            "for m, cfg in [\n"
            "    ('radar_unet', 'configs/radar_unet.yaml'),\n"
            "    ('radar_diffusion', 'configs/radar_diffusion.yaml'),\n"
            "]:\n"
            "    if RUN_INFERENCE or not paths.preds_path(m, 'test').exists():\n"
            "        run_cmd(f'PYTHONPATH=src python -m aml.radar_train --config {cfg} --predict-only test --allow-test')\n"
            "    else:\n"
            "        run_cmd(f'PYTHONPATH=src python -m aml.radar_train --eval-model {m} --split test --allow-test')\n"
            "run_cmd('PYTHONPATH=src python -m aml.radar_train --plot --split test --allow-test')\n\n"
            "print(f'\\nAll 2023 test inference + scoring finished in {(time.time() - t_inf)/60:.1f} min.')"
        ),
        md(
            "## 5. Quantitative Results Tables (2022 Validation & 2023 Test)\n"
            "For deterministic models (`M = 1`), CRPS equals MAE. A generative model adds probabilistic skill "
            "when its ensemble **CRPS** beats the U-Net's **MAE**."
        ),
        code(
            "import json\n"
            "from aml import paths\n\n"
            "def print_table(title: str, models: list[str], split: str) -> None:\n"
            "    print(f'\\n=== {title} ({split}) ===')\n"
            "    print(f\"{'Model':<20} {'M':>2} {'N':>5} {'RMSE':>7} {'MAE':>7} {'Bias':>8} {'CRPS':>7} {'CSI@1':>7} {'CSI@5':>7} {'CSI@10':>7}\")\n"
            "    print('-' * 90)\n"
            "    for m in models:\n"
            "        f = paths.metrics_path(m, split)\n"
            "        if not f.exists():\n"
            "            continue\n"
            "        d = json.loads(f.read_text())\n"
            "        a = d['all']\n"
            "        print(f\"{m:<20} {d['n_members']:>2} {d['n_hours']:>5} {a['rmse']:>7.4f} {a['mae']:>7.4f} \"\n"
            "              f\"{a['bias']:>+8.4f} {a['crps']:>7.4f} {a['csi_1']:>7.4f} {a['csi_5']:>7.4f} {a['csi_10']:>7.4f}\")\n\n"
            "pardig_models = ['bilinear', 'unet', 'unet_terrain', 'gan', 'diffusion', 'diffusion_residual', 'mixed']\n"
            "radar_models = ['radar_bilinear', 'radar_unet', 'radar_diffusion']\n\n"
            "print_table('PARDIG 10 km', pardig_models, 'val')\n"
            "print_table('PARDIG 10 km', pardig_models, 'test')\n"
            "print_table('RRBF-KMA 4 km Radar', radar_models, 'val')\n"
            "print_table('RRBF-KMA 4 km Radar', radar_models, 'test')"
        ),
        md(
            "## 6. Qualitative & Diagnostic Figures (Inline)\n"
            "- **Power Spectra (2023 Test):** Direct and residual diffusion track PARDIG across all spatial scales "
            "(wavenumbers 1–32), whereas U-Net and U-Net+terrain blur away small-scale variance.\n"
            "- **Rank Histograms (2023 Test):** CorrDiff-style residual diffusion cuts the rank-0 dry-pixel drizzle "
            "spike from ~52% down to ~22%.\n"
            "- **Ensemble Members & 4 km Radar Panels:** Visual comparison of generative diversity and 4 km radar recovery."
        ),
        code(
            "from IPython.display import Image, display\n"
            "from aml import paths\n\n"
            "fig_dir = paths.figures_dir()\n"
            "figures = [\n"
            "    ('PARDIG 2023 Test: All-Model Power Spectra', 'test_spectra_all.png'),\n"
            "    ('PARDIG 2023 Test: Ensemble Rank Histograms', 'test_rank_hist.png'),\n"
            "    ('T1 Validation: ERA5 / U-Net / PARDIG Panels', 't1_val_panels.png'),\n"
            "    ('T2 Validation: Diffusion Ensemble Members vs PARDIG', 't2_val_members.png'),\n"
            "    ('T3 Test: GAN Ensemble Members vs PARDIG', 'gan_test_members.png'),\n"
            "    ('T5 Ablation: ARCO-ERA5 Elevation & Land-Sea Mask', 't5_terrain.png'),\n"
            "    ('T4 4 km Radar Test: Downscaling Panels', 't4_radar_test_panels.png'),\n"
            "    ('T4 4 km Radar Test: Power Spectrum', 't4_radar_test_spectra.png'),\n"
            "]\n"
            "for title, fname in figures:\n"
            "    p = fig_dir / fname\n"
            "    if p.exists():\n"
            "        print(f'\\n--- {title} ({fname}) ---')\n"
            "        display(Image(str(p)))\n"
            "    else:\n"
            "        print(f'[skipped missing figure: {fname}]')"
        ),
        md(
            "## 7. T6 Chungcheong Flood Case Study (July 13–16, 2023 vs 4 km RRBF-KMA Radar)\n"
            "Evaluates all 10 km models, PARDIG, and native 4 km radar-trained models directly against "
            "4 km KMA gauge-merged radar observations over the 96-hour July 2023 Chungcheong extreme flood "
            "(strict UTC intersection, 100% valid pixels, zero radar reprojection)."
        ),
        code(
            "run_cmd('PYTHONPATH=src python -m aml.flood --allow-test')\n\n"
            "for title, fname in [\n"
            "    ('T6 Flood Panels (5 Peak Hours vs 4 km Radar)', 't6_flood_panels.png'),\n"
            "    ('T6 96-Hour Chungcheong Domain-Mean & Peak Time Series', 't6_flood_timeseries.png'),\n"
            "    ('T6 Quantitative Summary vs 4 km Radar', 't6_flood_vs_radar_summary.png'),\n"
            "    ('T6 10 km Residual Diffusion vs Native 4 km Radar Diffusion', 't6_flood_10km_vs_4km_radar.png'),\n"
            "]:\n"
            "    p = paths.figures_dir() / fname\n"
            "    if p.exists():\n"
            "        print(f'\\n--- {title} ({fname}) ---')\n"
            "        display(Image(str(p)))\n\n"
            "print(f'\\nTotal notebook runtime: {(time.time() - t_notebook_start)/60:.1f} min.')"
        ),
        md(
            "## 8. Key Takeaways, Limitations & References\n\n"
            "### Key Findings\n"
            "1. **Generative models beat deterministic MSE on probabilistic skill and extremes:** On unseen 2023 test data, "
            "Residual Diffusion cuts CRPS by **24.2%** vs U-Net (`0.3267` vs `0.4310`), achieves **20×** higher `CSI@10`, "
            "and matches PARDIG's spatial power spectrum across all wavenumbers.\n"
            "2. **Multi-model ensembling (Mixed M=20 = 10 Diffusion + 10 GAN)** achieves the lowest overall RMSE (`1.7937`), "
            "beating even the deterministic MSE U-Net (`1.8092`).\n"
            "3. **Terrain ablation (T5):** Adding coarse ERA5 elevation and land-sea mask to the U-Net did not improve "
            "validation or test metrics (`MAE 0.4340` vs `0.4310`), so it was excluded from diffusion.\n"
            "4. **4 km Radar & July 2023 Flood Case Study (T4 + T6):** While 10 km PARDIG-trained models hit PARDIG's "
            "75 mm/h cap (`74.9 mm/h`), native 4 km Radar Diffusion breaks the cap (`125.4 mm/h` vs KMA radar `119.2 mm/h`) "
            "and achieves the best flood CRPS (`1.1526`, **-22.5%** vs Radar U-Net).\n\n"
            "### Limitations\n"
            "- **PARDIG is an AI estimate, not a direct gauge observation:** its skill is weaker over complex terrain and "
            "peak rates are capped at 75 mm/h (highlighted by the July 2023 flood vs KMA radar).\n"
            "- **Single-variable conditioning:** conditioning only on ERA5 precipitation omits wind, humidity, and pressure "
            "predictors that could further improve convective localization.\n"
            "- **Hourly static frames:** temporal coherence across consecutive hours is not enforced.\n\n"
            "### References\n"
            "- **PARDIG:** Shalev et al., *PARDIG: Global Precipitation Estimates Learned from Sparse Satellite Observations*, arXiv:2611.13941, 2026.\n"
            "- **RRBF-KMA:** Ryu, Song, Lim, Lee, *RRBF-KMA: High-resolution radar-gauge merged precipitation dataset for South Korea (2016–2024)*, ESSD preprint essd-2026-302.\n"
            "- **ERA5:** Hersbach et al., *The ERA5 global reanalysis*, QJRMS, 2020. ARCO-ERA5 (Google Research).\n"
            "- **Related Work:** spateGAN-ERA5 (Glawion et al., *npj Climate and Atmospheric Science*, 2025); "
            "CorrDiff (Mardani et al., arXiv:2309.15214); DGMR (Ravuri et al., *Nature*, 2021)."
        ),
    ])

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    out = REPO / "notebooks" / "final.ipynb"
    nb = build_notebook()
    out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {out} ({len(nb['cells'])} cells, {out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
# done
