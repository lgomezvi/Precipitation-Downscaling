# stage.md: where we left off

**This is the first file every agent reads and the last file it touches.** CLAUDE.md is the contract (what to build). This file is the state (what is built, who touched it last, what comes next).

## Rules for this file

1. **Start of session:** `git switch main && git pull`, read this file top to bottom, then CLAUDE.md. Pick up from your ticket's "Next step".
2. **End of session** (even if unfinished or broken): commit and push your ticket branch first, then update this file on `main`:
   ```bash
   git switch main && git pull
   # edit ONLY your ticket's section below + the board row
   git add stage.md && git commit -m "stage: T<N> <one-line summary>" && git push
   git switch t<N>-<name>
   ```
3. **Never edit stage.md on a ticket branch.** It lives on `main` only, so ticket merges never conflict on it.
4. **Only edit your own ticket's section** and its row in the board. Do not rewrite other tickets' entries.
5. Add log lines at the **top** of your section's log (newest first). Keep each line short: date/time, who, what changed, result.
6. Status values: `not started` · `in progress` · `blocked` · `waiting on Colab run` · `review` · `done` · `cut`.
7. If something blocks you that a human must decide, put it under **Needs a human** at the bottom, not just in your log.

---

## Board

Day 9 (Tue Dec 8, 2026). Freeze: Day 7 (Sun Dec 6, done). Submit: Day 10 (Wed Dec 9).

| Ticket | Owner | Branch | Status | Last touched (who, when) | Next step |
| --- | --- | --- | --- | --- | --- |
| T0 Scaffold | Laura | `main` | done | Antigravity for Laura, Dec 1 19:40 | none |
| T1 Baseline | Laura | `t1-baseline` | done | Antigravity for Laura, Dec 2 15:21 | Merged to `main`. Bar for T2/T3: val CRPS < 0.3245 mm/h |
| T2 Diffusion | Laura | `t2-diffusion` / `t2-residual-diffusion` | done | Antigravity for Laura, Dec 7 16:20 | Merged to `main`. Direct (`0.2419`), Residual (`0.2411`, best CRPS/CSI@10/calibration), Mixed M=20 (`1.4909` RMSE) all scored on val |
| T3 GAN | Matheo | `t3-gan` | done | Antigravity for Laura (verifying Matheo's branch), Dec 3 15:15 | Merged to `main` (val CRPS 0.2575 < U-Net MAE 0.3245, wet spread 1.06 mm/h) |
| T4 Radar | Ahmed | `t4-radar` | done | Antigravity for Laura (verifying Ahmed's branch), Dec 7 16:44 | Merged to `main`. Gate passed (32/32 months); 4 km Diffusion CRPS `0.4211` beats U-Net `0.5551` & bilinear `0.5968`, spectrum matches radar |
| T5 Terrain | Ahmed | `t5-terrain` | done | Antigravity for Laura (verifying Ahmed's branch), Dec 3 15:25 | Merged to `main`. Terrain did not beat plain U-Net (MAE 0.3252 vs 0.3245) -> not added to T2 |
| T6 Flood case | Matheo | `t6-flood` | done | Antigravity for Laura (verifying Matheo's branch), Dec 8 15:54 | Merged to `main`. 96 h Chungcheong vs 4 km radar scored; 4 km Radar Diffusion CRPS `1.1526`, Peak `125.4` vs radar `119.2 mm/h` |
| T7 Deliverables | All | `t7-final` | waiting on Colab run | Antigravity for Laura, Dec 8 15:58 | Teammate runs `notebooks/final.ipynb` (`t7-final`) on a fresh T4 runtime (`TRAIN = False`, < 30 min) + slides dry run |

---

## T0 Scaffold

- **Status:** done
- **Last touched:** Antigravity (agent) for Laura, Tue Dec 1 19:40
- **Where it stands:** Repo layout from CLAUDE.md section 5 is on `main`. All `src/aml/` modules are stubs with contract signatures that raise `NotImplementedError`. `requirements.txt` pinned to the Colab versions. 48 h fixtures (2023-07-14 to 07-15 UTC) in `tests/fixtures/`. `pytest` passes (import checks only).
- **Next step:** none.

**Log (newest first)**
- Dec 1 19:40, Antigravity for Laura: created stage.md.
- Dec 1 19:22, Antigravity for Laura: marked eval subset decided in CLAUDE.md; pinned zarr 3.4.2.
- Dec 1 19:17, Antigravity for Laura: added fixtures, pinned requirements.
- Dec 1 19:06, Antigravity for Laura: scaffolded repo, moved CLAUDE.md to root, AGENTS.md symlink.

## T1 Baseline

- **Status:** done
- **Last touched:** Antigravity (agent) for Laura, Wed Dec 2 15:21
- **Where it stands:** Merged to `main`. `build_dataset.py` built the frozen `data/` files on Drive (July 2023 alignment check passed), both baselines scored on 2022 (`val`, 1,000 wet hours), and `t1_val_panels.png` generated. 41 CPU tests pass on `main`.
- **Next step:** none. (T2 and T3 must beat U-Net val MAE = `0.3245 mm/h` with val CRPS.)
- **Colab results:** (`val`, `n_hours = 1000`, all = wet):
  - **Bilinear ERA5:** RMSE `1.5772`, MAE `0.3960`, Bias `+0.0003`, CRPS `0.3960`, CSI@1 `0.4038`, CSI@5 `0.1249`, CSI@10 `0.0357`.
  - **U-Net:** RMSE `1.4953`, MAE `0.3245`, Bias `-0.1175`, CRPS `0.3245`, CSI@1 `0.4284`, CSI@5 `0.0707`, CSI@10 `0.0147`.
  - U-Net beats bilinear on val RMSE (`1.495 < 1.577`) and MAE (`0.325 < 0.396`); shows expected MSE blur and under-predicted heavy rain (`csi_5`, `csi_10`).

**Log (newest first)**
- Dec 2 15:21, Antigravity for Laura: verified U-Net beats bilinear on val, merged `t1-baseline` to `main`, 41 tests pass.
- Dec 2 14:45, Antigravity for Laura: fixed `raw_monthly_dir` in `paths.py` (`ERA5_PARDIG_2016_2023`).
- Dec 2 14:35, Antigravity for Laura: simplified `run.ipynb` clone for public repo and pushed to `main` + `t1-baseline`.
- Dec 2 07:16, Antigravity for Laura: unet, eval, plots, build_dataset, run.ipynb (`BRANCH` setting) pushed to `t1-baseline` (43f226f). 41 tests pass.
- Dec 2 07:12, Antigravity for Laura: shared pieces merged to `main` (c105c4a). Backbone bumped to 4 bottleneck blocks to hit ~7M params.
- Dec 1 20:04, Antigravity for Laura: decided with Laura: eval subset per split; build from Day 1 monthly `.npz`.

## T2 Diffusion

- **Status:** done
- **Last touched:** Antigravity (agent) for Laura, Mon Dec 7 16:20
- **Where it stands:** Both direct (`b48ae6d`) and CorrDiff-style residual (`1524381`) diffusion, plus the 20-member mixed ensemble (`diffusion + gan`) and calibration plots (`rank_hist`, all-model spectra), are merged to `main`. All models are ready for the one-time 2023 test-set scoring (`--allow-test`).
- **Next step:** Score frozen models once on 2023 `test` (`eval_idx_test.npy`), check `origin/t4-radar`, then T6 flood case study and T7 deliverables.
- **Colab results:** (`val`, `n_hours = 1000`, all = wet):
  - **Diffusion (direct, M=10):** RMSE `1.5119`, MAE `0.3821`, Bias `-0.0005`, **CRPS `0.2419`**, CSI@1 `0.4226`, **CSI@5 `0.1452`**, CSI@10 `0.0308`. Power spectrum tracks PARDIG closely.
  - **Diffusion (residual / CorrDiff, M=10):** RMSE `1.5190`, MAE `0.3830`, Bias `-0.0016`, **CRPS `0.2411` (best overall)**, CSI@1 `0.4203`, CSI@5 `0.1416`, **CSI@10 `0.0365` (best overall)**. Power spectrum matches PARDIG; rank-0 dry-pixel spike cut from ~53% to ~22% (much better calibrated).
  - **Mixed ensemble (Diffusion + GAN, M=20):** **RMSE `1.4909` (best overall, beats U-Net `1.4953`)**, MAE `0.3715`, Bias `-0.0054`, CRPS `0.2424`, **CSI@1 `0.4348` (best overall)**, CSI@5 `0.1368`, CSI@10 `0.0281`.

**Log (newest first)**
- Dec 7 16:20, Antigravity for Laura: verified `diffusion_residual` (CRPS `0.2411`, CSI@10 `0.0365`, much cleaner rank histogram) and `mixed` M=20 (RMSE `1.4909`, CSI@1 `0.4348`), merged `t2-residual-diffusion` to `main` (`1524381`).
- Dec 3 15:42, Antigravity for Laura: pushed `t2-residual-diffusion` (`7b1de17`) with (1) `aml.eval --model mixed` (20-member Diffusion+GAN) + `aml.plots --calibration` (rank histograms & all-model spectra) and (2) CorrDiff-style `diffusion_residual` (`configs/diffusion_residual.yaml`, isolated checkpoint/preds). 55 CPU tests pass (52 s). Waiting on Colab run.
- Dec 3 14:44, Antigravity for Laura: verified T2 val metrics (CRPS 0.2419, spectrum matches PARDIG), merged `t2-diffusion` to `main`, 44 tests pass.
- Dec 2 16:17, Antigravity for Laura: implemented T2 direct conditional diffusion, `--t2` plots, `run.ipynb` cells, and CPU/fixture tests on `t2-diffusion` (`44 passed`). Open decision 2 settled (direct first).

## T3 GAN

- **Status:** done
- **Last touched:** Antigravity (agent) for Laura (verifying Matheo's `t3-gan`), Thu Dec 3 15:15
- **Where it stands:** Merged to `main`. Conditional GAN implemented in `src/aml/gan.py`, `configs/gan.yaml`, and `tests/test_gan.py` (`UNetBackbone(noise_inject=True)`, PatchGAN critic with spectral norm, hinge loss, 4-sample mean-L1 collapse guard, `last.pt` resume, `best.pt` by val CRPS). Trained 24 epochs / 180 min in Colab (resumed from `last.pt` at epoch 18); best checkpoint at epoch 4. Both "Done when" criteria pass: val CRPS (`0.2575`) < U-Net val MAE (`0.3245`), and wet member spread (`1.0601 mm/h` at best epoch) >> `0.05 mm/h`. 49 CPU tests pass on `main`.
- **Next step:** none (passed ahead of Day 5 kill rule). Team needs open decision 3 (reporting equal weight vs focus on one vs mixed 20-member ensemble) by Day 7 since both T2 and T3 passed.
- **Colab results:** (`val`, `n_hours = 1000`, `M = 10`, all = wet, best at epoch 4):
  - **GAN:** RMSE `1.5329`, MAE `0.3812`, Bias `-0.0103`, **CRPS `0.2575`**, CSI@1 `0.4144`, **CSI@5 `0.1269`**, **CSI@10 `0.0308`**, wet member spread `1.0601 mm/h`.
  - Beats U-Net on CRPS (`0.2575` vs `0.3245`, -20.6%), Bias (`-0.0103` vs `-0.1175`), CSI@5 (`0.1269` vs `0.0707`), and CSI@10 (`0.0308` vs `0.0147`). Members 1–4 show sharp, diverse rainfall structures.

**Log (newest first)**
- Dec 3 15:15, Antigravity for Laura: verified `origin/t3-gan` (`7b39137`) spec + Colab metrics (val CRPS 0.2575, wet spread 1.0601 mm/h), merged cleanly to `main`, 49 tests pass.

## T4 Radar

- **Status:** done
- **Last touched:** Antigravity (agent) for Laura (verifying Ahmed's `t4-radar`), Mon Dec 7 16:44
- **Where it stands:** Merged to `main` (`69ab1b8`). Phase 1 gate passed: all 32 months (Jun–Sep 2016–2023) extracted cleanly at 4 km (128×128 crop) with `alignment_2023_07_15T00` OK (`radar_peak = 39.15 mm/h`, `corr_era5_radar = 0.5472`). Phase 2 trained masked 4 km U-Net and 4 km Diffusion on T4 GPU, scored on 2022 `val` (`n_hours = 1000`), and generated panel + power spectrum figures. `notebooks/run.ipynb` unified on `main` with T4 Phase 1 & 2 cells.
- **Next step:** none (unblocks T6 flood case study vs radar, and ready for Day 7/8 test-set scoring if desired).
- **Colab results:** (4 km RRBF-KMA `val`, `n_hours = 1000`):
  - **Radar Bilinear ERA5:** RMSE `2.2470`, MAE/CRPS `0.5968`, Bias `-0.1717`, CSI@1 `0.4259`, CSI@5 `0.1859`, CSI@10 `0.0723`.
  - **Radar U-Net (25 ep, 36.7 min):** RMSE `2.2549`, MAE/CRPS `0.5551`, Bias `-0.3044`, CSI@1 `0.4215`, CSI@5 `0.1036`, CSI@10 `0.0197`.
  - **Radar Diffusion (40 ep, 109.1 min, M=10):** **RMSE `2.2262` (best)**, MAE `0.6569`, **Bias `-0.0514` (best)**, **CRPS `0.4211` (best, -24.1% vs U-Net)**, CSI@1 `0.4140`, **CSI@5 `0.1994` (best)**, CSI@10 `0.0700` (3.5× U-Net). Power spectrum tracks 4 km radar truth closely down to 8 km wavelength.

**Log (newest first)**
- Dec 7 16:44, Antigravity for Laura: verified Ahmed's `origin/t4-radar` (`d9d08ee`) + gate & val metrics, merged to `main` (`69ab1b8`), unified `notebooks/run.ipynb` with T4 Phase 1 & 2 cells.

## T5 Terrain

- **Status:** done
- **Last touched:** Antigravity (agent) for Laura (verifying Ahmed's `t5-terrain`), Thu Dec 3 15:25
- **Where it stands:** Merged to `main` (`2489fbb`). Extracted ARCO-ERA5 `geopotential_at_surface / 9.81` and `land_sea_mask` to `static/{elev,lsm}.npy` (visually verified south-to-north over Korea), added optional 3-channel terrain mode to `src/aml/unet.py` (`configs/unet_terrain.yaml`), and scored on 2022 `val`. Unified `notebooks/run.ipynb` on `main` to include T1, T2, T3, and T5 cells. 53 CPU tests pass on `main`.
- **Next step:** none. Per CLAUDE.md T5 rule ("Add to T2 only if it wins on val"), terrain is **not** added to T2; report as a clean ablation row in the slides.
- **Colab results:** (`val`, `n_hours = 1000`, all = wet):
  - **U-Net + terrain:** RMSE `1.5102`, MAE `0.3252`, Bias `-0.1389`, CRPS `0.3252`, CSI@1 `0.4087`, CSI@5 `0.0655`, CSI@10 `0.0149`.
  - **vs plain U-Net:** RMSE `1.4953`, MAE `0.3245`, Bias `-0.1175`, CSI@1 `0.4284`, CSI@5 `0.0707`, CSI@10 `0.0147`. Plain U-Net wins on RMSE, MAE, Bias, CSI@1, and CSI@5.

**Log (newest first)**
- Dec 3 15:25, Antigravity for Laura: verified Ahmed's `origin/t5-terrain` (`a23b6d9`) + Colab metrics, merged to `main`, unified `notebooks/run.ipynb` with T1/T2/T3/T5 cells, 53 tests pass.

## T6 Flood case study

- **Status:** done
- **Last touched:** Antigravity (agent) for Laura (verifying Matheo's `t6-flood`), Tue Dec 8 15:54
- **Where it stands:** Merged to `main` (`4d826e5`). Implemented `src/aml/flood.py`, `tests/test_t6_flood.py` (74 tests total), and added T6 cells to `notebooks/run.ipynb`. Ran `aml.flood --allow-test` on Colab CPU reusing frozen 2023 test predictions across all 96 hours (2023-07-13T00:00–2023-07-16T23:00 UTC, 100.0% valid pixels, 10 km fields bilinearly interpolated to native 4 km Chungcheong radar grid with zero radar reprojection). Saved `metrics/t6_flood_vs_radar.json` and 4 figures (`t6_flood_panels.png`, `t6_flood_timeseries.png`, `t6_flood_vs_radar_summary.png`, `t6_flood_10km_vs_4km_radar.png`).
- **Next step:** none (ready to include in T7 `notebooks/final.ipynb` and slides).
- **Colab results:** (96 h Chungcheong flood vs 4 km RRBF-KMA Radar; radar p99 `20.49`, Peak `119.2 mm/h`):
  - **10 km→4 km:** ERA5 (CRPS `1.4858`, Peak `20.1`), PARDIG (CRPS `0.9800`, Peak `73.5`), U-Net (CRPS `1.4785`, CSI@10 `0.0000`, Peak `9.7`), U-Net+terrain (CRPS `1.4796`, Peak `6.2`), GAN (CRPS `1.2285`, Peak `37.3`), Diffusion direct (CRPS `1.2257`, Peak `74.7`), **Diffusion residual** (CRPS `1.2261`, CSI@5 `0.0858`, CSI@10 `0.0079`, Peak `74.9`), **Mixed M=20** (CRPS `1.2138`, CSI@1 `0.4671`, Peak `56.0`).
  - **Native 4 km:** ERA5 (CRPS `1.4865`, Peak `20.6`), Radar U-Net (CRPS `1.4865`, CSI@10 `0.0007`, Peak `11.4`), **Radar Diffusion** (**CRPS `1.1526` best overall, -22.5% vs U-Net/ERA5**, Bias `-0.4771`, CSI@5 `0.1655`, CSI@10 `0.0261`, p99 `15.33`, **Peak `125.4 mm/h`** breaking PARDIG's 75 mm/h cap to match radar `119.2 mm/h`).

**Log (newest first)**
- Dec 8 15:54, Antigravity for Laura: verified Matheo's `origin/t6-flood` (`f64e95f`, 74 tests pass) + 96 h vs-radar flood metrics & 4 figures, merged cleanly to `main` (`4d826e5`).

## T7 Deliverables

- **Status:** waiting on Colab run
- **Last touched:** Antigravity (agent) for Laura, Tue Dec 8 15:58
- **Where it stands:** Built self-contained `notebooks/final.ipynb` (37 cells, 21 `%%writefile` cells copying all 14 `src/aml/*.py` modules + 7 `configs/*.yaml` files verbatim, generated by `scripts/build_final_notebook.py`) on branch `t7-final` (`256af49`). Default `TRAIN = False`, `RUN_INFERENCE = True` loads all frozen checkpoints from Drive, regenerates 2023 test predictions for all 7 PARDIG models + 3 Radar models, prints val & test tables, renders all inline figures, and runs T6 `aml.flood --allow-test` (~15 min on a T4; `RUN_INFERENCE = False` takes ~2 min). Validated JSON + byte-for-byte `%%writefile` match + Python AST on all cells.
- **Next step:** Have a teammate who did not write the code run `notebooks/final.ipynb` from `t7-final` on a fresh Colab T4 runtime (Runtime -> Run all) with `TRAIN = False`, confirm zero errors and `< 30 min` runtime, then merge `t7-final` to `main`. Complete 20-minute slide deck dry run.

**Log (newest first)**
- Dec 8 15:58, Antigravity for Laura: generated and verified self-contained `notebooks/final.ipynb` + `scripts/build_final_notebook.py` on `t7-final` (`256af49`). Waiting on fresh-runtime Colab test.

---

## Frozen 2023 Test Results (scored once, Mon Dec 7)

### PARDIG 10 km (`test`, `n_hours = 1062` = 1,000 wet + Jul 13–16 flood days)

| Model | M | RMSE | MAE | Bias | **CRPS** | CSI@1 | CSI@5 | CSI@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bilinear | 1 | 1.8681 | 0.5120 | -0.0263 | 0.5120 | 0.4088 | 0.1364 | 0.0360 |
| unet | 1 | 1.8092 | **0.4310** | -0.1896 | 0.4310 | 0.4103 | 0.0638 | 0.0011 |
| unet_terrain | 1 | 1.8256 | 0.4340 | -0.2197 | 0.4340 | 0.3921 | 0.0299 | 0.0007 |
| gan | 10 | 1.8321 | 0.4994 | -0.0440 | 0.3435 | 0.4146 | 0.1067 | 0.0069 |
| diffusion | 10 | 1.8186 | 0.4976 | -0.0483 | 0.3288 | 0.4166 | 0.1091 | 0.0201 |
| **diffusion_residual** | 10 | 1.8128 | 0.4942 | -0.0534 | **0.3267** | 0.4136 | **0.1199** | **0.0216** |
| **mixed (Diff+GAN)** | 20 | **1.7937** | 0.4865 | -0.0461 | 0.3277 | **0.4314** | 0.1053 | 0.0079 |

### RRBF-KMA 4 km Radar (`test`, `n_hours = 1037`)

| Model | M | RMSE | MAE | Bias | **CRPS** | CSI@1 | CSI@5 | CSI@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| radar_bilinear | 1 | 2.5872 | 0.7643 | -0.2474 | 0.7643 | **0.4034** | **0.1503** | **0.0512** |
| radar_unet | 1 | 2.6079 | **0.7153** | -0.4239 | 0.7153 | 0.3784 | 0.0658 | 0.0050 |
| **radar_diffusion** | 10 | **2.5594** | 0.8217 | **-0.1403** | **0.5527** | 0.4005 | 0.1442 | 0.0234 |

---

## Needs a human

- [x] Laura: add Ahmed and Matheo as GitHub collaborators.
- [x] Laura: share `MyDrive/aml/`; Ahmed and Matheo add a shortcut to it in My Drive.
- [x] Team: open decision 2 (diffusion direct vs residual), before T2 starts.
- [ ] Team: open decision 3 (reporting if both generative models pass), by Day 7.
