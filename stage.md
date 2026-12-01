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
| T1 Baseline | Laura | `t1-baseline` | waiting on Colab run | Antigravity for Laura, Dec 2 07:16 | Laura runs T1 cells in `notebooks/run.ipynb`, pastes JSONs back |
| T2 Diffusion | Laura | `t2-diffusion` | not started | none | Can start: shared pieces on `main`. Needs open decision 2 |
| T3 GAN | Matheo | `t3-gan` | not started | none | Can start: branch from `main`, use `UNetBackbone(noise_inject=True)` |
| T4 Radar | Ahmed | `t4-radar` | not started | none | `scripts/radar_extract.py`; gate end of Day 3 |
| T5 Terrain | Ahmed | `t5-terrain` | not started | none | After T1 U-Net lands |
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

- **Status:** waiting on Colab run
- **Last touched:** Antigravity (agent) for Laura, Wed Dec 2 07:16
- **Where it stands:** All T1 code written; 41 CPU tests pass in about 12 s (unit tests on random tensors, plus an end-to-end fixture test that runs build_dataset, U-Net train and resume, preds, eval and figure in a temp `AML_ROOT`).
  - On `main` already (merged early so T2/T3 can start): `paths.py` (default `/content/drive/MyDrive/aml`, override `AML_ROOT`), `data.py` (transforms, `is_wet`, `training_subset`, `eval_subset`, `load_split` with the test split locked unless `allow_test=True`, `DownscalingDataset`), `backbone.py` (`UNetBackbone`, 7.08M params, `time_embed=` and `noise_inject=` hooks), `metrics.py` (fair CRPS via sorted identity, CSI, spectrum, rank hist with random tie-break).
  - On `t1-baseline` only: `unet.py` (AdamW 2e-4, batch 32, MSE in model space, AMP, 1 h budget across sessions, atomic `last.pt` save every 15 min + each epoch, `best.pt` by val MAE on `eval_idx_val`), `eval.py` (`--model bilinear` also writes its preds from X), `plots.py` (`--t1` = 3 wettest val eval hours), `scripts/build_dataset.py` (reads Day 1 monthly `.npz` in `ERA5_PARADIG_2016_2023/`, auto-detects keys X/era5, Y/pardig, time, flips lat if needed, drops NaN/duplicate hours, clamps to [0, 75], writes splits + `idx_train` + `eval_idx_{val,test}`, runs the July 2023 alignment check and fails loudly if it does not hold).
  - Contract change (human decision Day 2): `eval_idx_{val,test}.npy` instead of one `eval_idx.npy`. CLAUDE.md updated.
- **Next step:** Laura runs in Colab on branch `t1-baseline` (T4 GPU): build_dataset, eval bilinear, unet, eval unet, plots --t1. Paste the printed build report, both metrics JSONs, and the figure. If the U-Net beats bilinear on val RMSE and MAE (all and wet) and alignment is ok, merge `t1-baseline` to `main`.
- **Unknowns to check in the Colab output:** the actual key names inside the Day 1 `.npz` (script handles X/Y/time and era5/pardig/time); whether the .npz include latitude (if not, flip check is skipped and the alignment check is the guard).
- **Colab results:** none yet.

**Log (newest first)**
- Dec 2 07:16, Antigravity for Laura: unet, eval, plots, build_dataset, run.ipynb (`BRANCH` setting) pushed to `t1-baseline` (43f226f). 41 tests pass.
- Dec 2 07:12, Antigravity for Laura: shared pieces merged to `main` (c105c4a). Backbone bumped to 4 bottleneck blocks to hit ~7M params.
- Dec 1 20:04, Antigravity for Laura: decided with Laura: eval subset per split; build from Day 1 monthly `.npz`.

## T2 Diffusion

- **Status:** not started
- **Last touched:** none
- **Where it stands:** Stub only. Open decision 2 (direct vs residual) still with the humans.
- **Next step:** wait for the T1 shared pieces on `main`.
- **Colab results:** none yet.

**Log (newest first)**
- (empty)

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

- [ ] Laura: add Ahmed and Matheo as GitHub collaborators.
- [ ] Laura: share `MyDrive/aml/`; Ahmed and Matheo add a shortcut to it in My Drive.
- [ ] Team: open decision 2 (diffusion direct vs residual), before T2 starts.
- [ ] Team: open decision 3 (reporting if both generative models pass), by Day 7.
