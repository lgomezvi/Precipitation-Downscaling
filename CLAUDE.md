# AML Downscaling Project: Agent Handoff

**First and last: read `stage.md` at the start of every session and update your ticket's section in it at the end (rules are at the top of that file).** It records who touched which ticket last and where they left off.

Read this whole file before you change any code. It is the single source of truth for scope, data, interfaces and rules. If this file and a ticket disagree, this file wins. If you think this file is wrong, stop and tell the human. Do not change it yourself.

Last updated: Day 2 (Tue Dec 1, 2026).

## 1. Goal

Train generative models that turn coarse ERA5 rainfall (0.25 deg, about 25 km) into finer rainfall maps (0.1 deg, about 10 km) over South Korea, with calibrated uncertainty from ensembles.

- Course: DATA303 Advanced Machine Learning, team project, 3 people.
- Requirement: a generative model, quantitative and qualitative evaluation, runs in Google Colab, 20-minute presentation.
- Deadline: Day 10 (Wed Dec 9, 2026). Models freeze on Day 7 (Sun Dec 6).
- Motivation for slides: farmers need local rainfall for crop placement and irrigation; global models give one number per 25 km cell.

### What we compare

| Model | Type | Role |
| --- | --- | --- |
| Bilinear ERA5 | Interpolation | Floor. Every model must beat it |
| U-Net | Deterministic, MSE | Baseline. Expected to win on RMSE but look blurry |
| Diffusion | Generative | Must-ship model |
| GAN | Generative | Second model. Can be cut on Day 5 |

Main expected result: the generative models win on CRPS, CSI at high thresholds and power spectrum, even if the U-Net wins on RMSE.

### Out of scope

- Temporal downscaling (we stay hourly).
- Other variables (temperature, wind).
- Cloned research repos as training code (spateGAN-ERA5, CorrDiff). We write our own small models.
- Any region other than the fixed South Korea box.

## 2. Status

### Done (Day 1, Mon Nov 30)

- PARDIG-NRT hourly target extracted for 2016 to 2025 over the Korea box. Took about 5 minutes (23 s per strip, 13 strips).
- ERA5 extracted for 2016 to 2023 and merged with PARDIG.
- July 2023 alignment check passed: rain band over Chungcheong at 2023-07-15T00 UTC, peak about 12 mm/h, map not flipped.
- U-Net smoke test on July 2023 (random hour split, so optimistic):

| | RMSE (mm/h) | MAE (mm/h) |
| --- | --- | --- |
| Interpolated ERA5 (all 744 hours) | 2.081 | 0.485 |
| U-Net, epoch 5 (val hours) | 1.952 | 0.364 |

- ERA5 underestimates mean rain by about 8% (0.388 vs 0.420 mm/h in July 2023).
- Radar (RRBF-KMA) read benchmark: 0.19 s per file, about 14 minutes per month. Radar is approved as a second experiment, gated (see T4).

### Decisions taken

- Training target: PARDIG. Radar is a gated second experiment.
- Day 2 starts with a full U-Net run on 2016 to 2021, scored on 2022.
- Workflow: code lives in this repo, agents write and test it, Colab only runs it.
- Evaluation subset (decided Day 2): 1,000 wet hours from the split (seed 42) plus every hour of 2023-07-13 to 2023-07-16. See section 4, Evaluation.

### Open decisions (human decides, do not assume)

1. ~~Test subset~~ Decided Day 2: 1,000 wet hours plus flood days. Moved to "Decisions taken".
2. Diffusion: direct conditional first with CorrDiff residual as Day 5 fallback (suggested), or residual from the start.
3. Reporting if both generative models pass: equal weight (suggested), focus on one, or a mixed 20-member ensemble.

## 3. Data sources

| Role | Dataset | Native form | Access |
| --- | --- | --- | --- |
| Input | ERA5 `total_precipitation` (ARCO-ERA5) | 0.25 deg, hourly accumulation in m, UTC | `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`, anonymous |
| Target | PARDIG-NRT (Google DeepMind, CC BY 4.0) | 0.1 deg, 15 min instantaneous rate in m/h, UTC, capped at 75 mm/h | `gs://pardig_1/NRT/zarr_rechunked_as_timeseries/2016_to_2025/predictions.zarr`, needs a signed-in Google account |
| Second target | RRBF-KMA (Zenodo 10.5281/zenodo.19491708 and 19562910, CC BY 4.0) | 0.5 km, 10 min mean rate in mm/h, KST, Lambert Conformal grid 2305 x 2881, variable `RR` | Monthly `YYYYMM.tar.gz`, about 0.7 to 1.3 GB each |

### Known traps

- PARDIG units are m/h. Multiply by 1000. A max near 0.075 means you forgot.
- PARDIG latitude runs south to north in Zarr. ERA5 usually runs north to south. Flip before joining.
- PARDIG longitude is 0 to 360. Fine for Korea, no conversion needed.
- Use the PARDIG time-series store. The spatial store downloads the whole globe per hour.
- The PARDIG archive starts at 2016-01-01T07:45. The first hour has one frame. It is dropped.
- RRBF-KMA times are KST (UTC+9). Subtract 9 hours. Average six 10-minute files into each UTC hour.
- RRBF-KMA: do not reproject the radar. Block-average on its own grid (8 x 8 gives 4 km, shape 360 x 288) and interpolate coarse data onto the radar lat/lon points from the Part 2 grid file.
- RRBF-KMA: check for fill values outside radar range before averaging. Mask them.
- PARDIG is an AI estimate, not an observation. Skill is weaker over mountains and peak rates are capped. Say this in the slides.

## 4. Frozen contract

Every ticket uses this contract. No ticket changes it.

### Grid and time

- Grid: 64 x 64 at 0.1 deg. Latitude 33.0 to 39.3 N, south to north. Longitude 124.5 to 130.8 E.
- Time: UTC. The value at T is the hour ending at T. PARDIG hourly = mean of frames at T-45, T-30, T-15, T min.
- Units on disk: mm/h, float32.

### Splits

- Train: 2016 to 2021. Validate: 2022. Test: 2023.
- Test data is used once, on Day 7, after checkpoints freeze. All tuning and model selection use 2022.
- Wet hour: at least 5% of pixels have PARDIG >= 0.1 mm/h.
- Training subset: all wet hours plus a random 10% of dry hours, seed 42.
- Clip ERA5 input at 75 mm/h.

### Files in `MyDrive/aml/` (data never goes in git)

```
data/X_{train,val,test}.npy        (N, 64, 64) float32 mm/h, ERA5 on 0.1 deg grid
data/Y_{train,val,test}.npy        (N, 64, 64) float32 mm/h, PARDIG hourly
data/t_{train,val,test}.npy        (N,) datetime64, UTC
data/idx_train.npy                 indices of the training subset
data/eval_idx_{val,test}.npy       fixed evaluation subsets (val: 1,000 wet; test: + flood days)
static/elev.npy, static/lsm.npy    (64, 64), terrain ablation only
checkpoints/{model}/last.pt, best.pt
preds/{model}_{split}.npy          (N_eval, M, 64, 64) float16 mm/h, M=1 if deterministic
metrics/{model}_{split}.json       one schema for all models
```

Load large arrays with `np.load(path, mmap_mode="r")`. Each full array is about 1.2 GB.

### Transform

- Model space: `z = log1p(mm_h) / log1p(75)`, range 0 to 1.
- Diffusion only: `2 * z - 1`, range -1 to 1.
- Invert to mm/h before every metric. Clamp negative outputs to 0 after inversion.

### Interface

```python
def predict(model, x_mmh: np.ndarray, n_members: int) -> np.ndarray:
    """x_mmh: (B, 64, 64) mm/h. Returns (B, n_members, 64, 64) mm/h, float32, >= 0."""
```

- Every model module exposes `predict()`.
- Evaluation reads only `preds/*.npy`. No model module imports another model module, except the CorrDiff fallback, which loads the frozen U-Net checkpoint.

### Evaluation

- `eval_idx_{split}.npy`: 1,000 wet hours from the split (seed 42) plus every hour of 2023-07-13 to 2023-07-16 that falls in it, so val has 1,000 hours and test 1,000 + 96 (minus overlap). Decided Day 2.
- Ensemble size M = 10 for generative models.
- Metrics, each on all hours and on wet hours only:
  - RMSE and MAE of the ensemble mean.
  - Bias: mean prediction minus mean truth.
  - CRPS, fair estimator: `mean_i |x_i - y| - sum_{i,j} |x_i - x_j| / (2 M (M - 1))`.
  - CSI at 1, 5 and 10 mm/h on the ensemble mean.
  - Radially averaged power spectrum, one member per hour.
  - Rank histogram, generative models only.
- Rule: for a deterministic model, CRPS = MAE. A generative model only adds value if its CRPS is below the U-Net MAE.

### Metrics JSON schema

```json
{
  "model": "diffusion",
  "split": "val",
  "n_hours": 1096,
  "n_members": 10,
  "checkpoint": "checkpoints/diffusion/best.pt",
  "git_commit": "abc1234",
  "all":  {"rmse": 0.0, "mae": 0.0, "bias": 0.0, "crps": 0.0, "csi_1": 0.0, "csi_5": 0.0, "csi_10": 0.0},
  "wet":  {"rmse": 0.0, "mae": 0.0, "bias": 0.0, "crps": 0.0, "csi_1": 0.0, "csi_5": 0.0, "csi_10": 0.0},
  "spectrum": {"wavenumber": [], "power_pred": [], "power_true": []},
  "rank_hist": []
}
```

### Shared U-Net backbone

- Channels 32, 64, 128, 256. Three downsamples (64 to 8). GroupNorm, SiLU. About 7M parameters.
- One implementation in `src/aml/backbone.py`, used by all three models. Result differences must come from the training method, not the architecture.
- Diffusion adds a timestep embedding. The GAN generator adds noise injection at each scale.

### Compute

- Free Colab T4. Mixed precision (AMP). Seed 42.
- Checkpoint to Drive every 15 minutes. Every training entry point resumes from `last.pt` automatically.
- Budgets: U-Net 1 h, GAN 3 h, diffusion 8 h (can span sessions).
- Keep the best checkpoint by val CRPS (val MAE for the U-Net).

## 5. Repo layout

```
CLAUDE.md                 this file (AGENTS.md is a copy or symlink)
stage.md                  live status and handoff log; first and last file each agent touches
README.md                 short human quick start
requirements.txt          pinned versions
configs/                  one YAML per model: unet.yaml, diffusion.yaml, gan.yaml
src/aml/
  paths.py                all Drive paths in one place
  data.py                 loading, transform, inverse, Dataset classes
  backbone.py             shared U-Net
  unet.py                 train(), predict()
  diffusion.py            train(), predict()
  gan.py                  train(), predict()
  metrics.py              rmse, mae, bias, crps, csi, spectrum, rank_hist
  eval.py                 preds/*.npy to metrics/*.json
  plots.py                standard figures
scripts/build_dataset.py  writes data/ files (T1 only)
scripts/radar_extract.py  T4 batch extraction
tests/                    CPU smoke tests, synthetic data only
notebooks/run.ipynb       thin Colab runner
notebooks/final.ipynb     self-contained submission (T7)
```

## 6. Workflow

1. A human gives an agent one ticket from section 8.
2. The agent works on a branch named `t<N>-<short-name>`, for example `t2-diffusion`.
3. The agent writes code and CPU tests. Tests use random tensors of shape (4, 64, 64) and must run in under 60 seconds with no GPU and no Drive.
4. `pytest tests/` must pass before any push.
5. The human runs the code in Colab through `notebooks/run.ipynb`:

```python
from google.colab import drive, auth
drive.mount("/content/drive")
auth.authenticate_user()  # needed for PARDIG only
!git clone https://github.com/lgomezvi/Precipitation-Downscaling || (cd <repo> && git pull)
%cd <repo>
!pip install -q -r requirements.txt
!PYTHONPATH=src python -m aml.diffusion --config configs/diffusion.yaml
```

6. The human pastes the metrics JSON and any figures back to the agent.
7. Merge to `main` only when the ticket's "Done when" passes.

## 7. Rules for agents

- Work on one ticket only. Do not edit files owned by another ticket.
- Write only to your own `checkpoints/{model}`, `preds/{model}*` and `metrics/{model}*`.
- Never write to `data/` unless your ticket is T1.
- Never load 2023 data during training or tuning.
- Never commit data, checkpoints or credentials.
- All paths come from `src/aml/paths.py`. No hard-coded Drive paths elsewhere.
- Every model outputs a metrics JSON. A model without one does not count.
- Every training script must resume from `last.pt` after a Colab disconnect.
- Prefer small and readable over clever. Each team member must be able to explain the code in the presentation.
- If a spec is unclear, ask the human. Do not guess.
- Agents have no access to Google Drive. Real data exists only in Colab.
- For local work use tests/fixtures/ only: 48 hours (2023-07-14 to 2023-07-15 UTC),
  X_48h.npy and Y_48h.npy (48, 64, 64) float32 mm/h, t_48h.npy, lat.npy, lon.npy.
- Unit tests use random tensors. Integration tests use the fixtures.
- Never write code that requires Drive to import or to run tests.

## 8. Tickets

Each ticket is a vertical slice: data to model to number to figure.

### T1: Baseline slice (Day 2, by midday)

- Goal: frozen dataset files and both baselines scored on 2022.
- Files: `paths.py`, `data.py`, `backbone.py`, `unet.py`, `metrics.py`, `eval.py`, `plots.py`, `scripts/build_dataset.py`, tests.
- Output: all `data/` files, `metrics/bilinear_val.json`, `metrics/unet_val.json`, figure of ERA5 / U-Net / PARDIG for 3 wet hours in 2022.
- Done when: U-Net beats bilinear on val RMSE and MAE, all hours and wet hours. July 2023 alignment still holds.
- Out of scope: test-year scoring.

### T2: Diffusion slice

- Goal: conditional diffusion, trained, sampled, scored on 2022.
- Spec: DDPM, cosine schedule, 1,000 steps, v-prediction (epsilon allowed), condition by concatenating ERA5 to the noisy target, EMA 0.999, DDIM sampling with 50 steps.
- Fallback on Day 5 if slow: CorrDiff style, diffuse `Y - unet(X)` with the frozen T1 U-Net.
- Output: `predict()`, `preds/diffusion_val.npy` (M=10), metrics JSON, figure of 4 members next to the truth.
- Done when: val CRPS < U-Net val MAE, and the power spectrum is closer to PARDIG than the U-Net spectrum.
- Can start before T1 lands, on synthetic data and a 10% subset.

### T3: GAN slice

- Goal: conditional GAN, trained, sampled, scored on 2022.
- Spec: generator = shared backbone with noise injection at each scale. Critic = PatchGAN, hinge loss, spectral norm.
- Collapse guard (required): per input, draw 4 samples and apply L1 between their mean and the target. Plain per-sample L1 makes the generator ignore noise.
- Output: `predict()`, `preds/gan_val.npy` (M=10), metrics JSON, member figure.
- Done when: val CRPS < U-Net val MAE, and mean member spread over wet pixels > 0.05 mm/h.
- Kill rule: no stable run by end of Day 5 means stop. Report as a documented negative result.

### T4: Radar slice (gated)

- Goal: same pipeline on radar observations at 4 km.
- Steps: extract June to September 2016 to 2023 (32 months); KST to UTC; hourly means; mask no-data; crop fixed 128 x 128; interpolate ERA5 onto radar points; train the best model from T2 or T3 (U-Net if short on time); score.
- Spec: masked loss and masked metrics. Same splits by year. Delete each raw archive after processing.
- Output: `metrics/radar_*.json`, comparison figure.
- Gate, end of Day 3 (Wed Dec 2): all 32 months present, no fill values, one July 2023 hour aligned. If it fails, T4 becomes the July 2023 check inside T6.

### T5: Terrain ablation (optional)

- Goal: measure whether elevation helps.
- Spec: elevation = ARCO-ERA5 `geopotential_at_surface` / 9.81, plus `land_sea_mask`, bilinear to the grid, normalized. Extra input channels to the U-Net only.
- Done when: one metrics row "U-Net + terrain" vs "U-Net". Add to T2 only if it wins on val.

### T6: Flood case study (Day 8)

- Goal: 2023-07-13 to 2023-07-16 over Chungcheong, every model vs PARDIG and radar.
- Output: figure with rows = hours, columns = ERA5, U-Net, GAN mean, diffusion mean, diffusion spread, PARDIG, radar. One slide scoring ERA5, PARDIG and each model against radar.

### T7: Deliverables (Days 9 and 10)

- `notebooks/final.ipynb`: self-contained. Copies each module in with `%%writefile` cells. `TRAIN = False` loads checkpoints from Drive and runs top to bottom in under 30 minutes on a T4. All plots inline.
- Slides, 20 minutes: motivation (2), data and why PARDIG (3), method and three models (4), results table and spectra (4), flood case study (3), limitations and next steps (2), questions.
- Done when: a teammate who did not write the code runs the notebook on a fresh runtime without errors, and the dry run is under 20 minutes.

## 9. Timeline

| Day | Date | Must finish | Gate |
| --- | --- | --- | --- |
| 1 | Mon Nov 30 | Data extraction, July 2023 merge, U-Net smoke test | Done |
| 2 | Tue Dec 1 | T1 by midday. T2 and T3 on a 10% subset. Radar extraction running | T1 done-when |
| 3 | Wed Dec 2 | T2 and T3 full training. T5 | Radar gate |
| 4 | Thu Dec 3 | Training. Val scoring each evening | |
| 5 | Fri Dec 4 | Full val metrics for T2 and T3 | Kill or fallback |
| 6 | Sat Dec 5 | Final training runs. T4 if gate passed | |
| 7 | Sun Dec 6 | Freeze. Test preds. Score test once | Freeze |
| 8 | Mon Dec 7 | T6. Results table and figures | |
| 9 | Tue Dec 8 | T7 notebook and slides | Fresh-runtime test |
| 10 | Wed Dec 9 | Dry run, fixes, submit | Submit |

### Owners

- Laura: T1, then T2.
- Ahmed: T4 extraction, U-Net support, then T5.
- Matheo: T3, then T6 and slides.

## 10. Citations for the slides

- PARDIG: Shalev et al., "PARDIG: Global Precipitation Estimates Learned from Sparse Satellite Observations", arXiv:2611.13941, 2026.
- RRBF-KMA: Ryu, Song, Lim, Lee, "RRBF-KMA: High-resolution radar-gauge merged precipitation dataset for South Korea (2016-2024)", ESSD preprint essd-2026-302.
- ERA5: Hersbach et al., 2020. ARCO-ERA5: Google Research.
- Related work: spateGAN-ERA5 (Glawion et al., npj Climate and Atmospheric Science, 2025); CorrDiff (Mardani et al., arXiv:2309.15214); DGMR (Ravuri et al., Nature, 2021).
