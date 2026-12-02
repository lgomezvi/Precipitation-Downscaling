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

Day 3 (Wed Dec 2, 2026). Freeze: Day 7 (Sun Dec 6). Submit: Day 10 (Wed Dec 9).

| Ticket | Owner | Branch | Status | Last touched (who, when) | Next step |
| --- | --- | --- | --- | --- | --- |
| T0 Scaffold | Laura | `main` | done | Antigravity for Laura, Dec 1 19:40 | none |
| T1 Baseline | Laura | `t1-baseline` | done | Antigravity for Laura, Dec 2 15:21 | Merged to `main`. Bar for T2/T3: val CRPS < 0.3245 mm/h |
| T2 Diffusion | Laura | `t2-diffusion` | waiting on Colab run | Antigravity for Laura, Dec 2 16:17 | Laura runs T2 cells in `notebooks/run.ipynb`, pastes JSON & figures back |
| T3 GAN | Matheo | `t3-gan` | not started | none | Can start: branch from `main`, use `UNetBackbone(noise_inject=True)` |
| T4 Radar | Ahmed | `t4-radar` | not started | none | `scripts/radar_extract.py`; gate end of Day 3 |
| T5 Terrain | Ahmed | `t5-terrain` | not started | none | Ready to start (T1 U-Net is on `main`) |
| T6 Flood case | Matheo | `t6-flood` | not started | none | Day 8 |
| T7 Deliverables | All | `t7-final` | not started | none | Days 9-10 |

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

- **Status:** waiting on Colab run
- **Last touched:** Antigravity (agent) for Laura, Wed Dec 2 16:17
- **Where it stands:** Open decision 2 settled: direct conditional diffusion first (CorrDiff residual as Day 5 fallback if needed). Implemented on `t2-diffusion`: `src/aml/diffusion.py` (cosine schedule, 1000 steps, v-prediction, ERA5 concatenated to noisy target in `[-1, 1]`, EMA 0.999, DDIM 50-step sampling, atomic `last.pt` save every 15 min + each epoch, `best.pt` by val CRPS on `eval_idx_val`), `configs/diffusion.yaml`, `plots.py --t2` (4 members vs PARDIG + spectra), `notebooks/run.ipynb` updated. 44 CPU tests pass in 43 s.
- **Next step:** Laura runs in Colab on branch `t2-diffusion` (T4 GPU): `aml.diffusion`, `aml.eval --model diffusion --split val`, `aml.plots --t2`. Paste val metrics JSON and figures. Done when val CRPS < `0.3245 mm/h` (U-Net MAE) and power spectrum beats U-Net.
- **Colab results:** none yet.

**Log (newest first)**
- Dec 2 16:17, Antigravity for Laura: implemented T2 direct conditional diffusion, `--t2` plots, `run.ipynb` cells, and CPU/fixture tests on `t2-diffusion` (`44 passed`). Open decision 2 settled (direct first).

## T3 GAN

- **Status:** not started
- **Last touched:** none
- **Where it stands:** Stub only.
- **Next step:** wait for the T1 shared pieces on `main`, then branch `t3-gan`.
- **Colab results:** none yet.

**Log (newest first)**
- (empty)

## T4 Radar

- **Status:** not started
- **Last touched:** none
- **Where it stands:** Stub only. Gate at end of Day 3 (Wed Dec 2): all 32 months, no fill values, one July 2023 hour aligned.
- **Next step:** branch `t4-radar`, write `scripts/radar_extract.py`, start extraction in Colab.
- **Colab results:** none yet.

**Log (newest first)**
- (empty)

## T5 Terrain

- **Status:** not started
- **Last touched:** none
- **Next step:** after the T1 U-Net is on `main`.

**Log (newest first)**
- (empty)

## T6 Flood case study

- **Status:** not started
- **Last touched:** none
- **Next step:** Day 8.

**Log (newest first)**
- (empty)

## T7 Deliverables

- **Status:** not started
- **Last touched:** none
- **Next step:** Days 9-10.

**Log (newest first)**
- (empty)

---

## Needs a human

- [x] Laura: add Ahmed and Matheo as GitHub collaborators.
- [x] Laura: share `MyDrive/aml/`; Ahmed and Matheo add a shortcut to it in My Drive.
- [x] Team: open decision 2 (diffusion direct vs residual), before T2 starts.
- [ ] Team: open decision 3 (reporting if both generative models pass), by Day 7.
