# DATA303 AML Final Presentation: Generative Precipitation Downscaling over South Korea

**Total time:** 20 minutes (18 min talk + 2 min Q&A)  
**Team:** Laura Gomez Villalba · Ahmed Ibrahim · Matheo  
**Suggested speaker split:**
- **Laura (6 min):** Slides 1–2 (Motivation), Slides 6, 8–9 (Method, Diffusion & Training Difficulty Walkthrough), Slide 16 (Limitations)
- **Ahmed (6 min):** Slides 3–5 (Data, PARDIG & 4 km Radar), Slide 11 (4 km Radar Results)
- **Matheo (6 min):** Slide 7 (GAN), Slide 10 (2023 Test Table & Spectra), Slides 12–15 (Concrete Event Walkthrough & Chungcheong Flood Case Study)

---

## Section 1: Motivation (2 min) — Slides 1–2

### Slide 1: Title — Generative Precipitation Downscaling over South Korea
- **Subtitle:** Turning 25 km Global Reanalysis (ERA5) into 10 km & 4 km Probabilistic Rainfall Maps
- **Visual:** Hero side-by-side crop from `figures/t6_flood_panels.png` (ERA5 blurry vs Diffusion sharp vs KMA Radar)
- **Team & Course:** DATA303 Advanced Machine Learning · Laura, Ahmed, Matheo

### Slide 2: Why Downscale Rainfall?
- **Problem:** Global weather models (ERA5) give **one number per ~25 km cell** (0.25°).
- **Real-world impact:** South Korean farmers need local rainfall for **crop placement and irrigation**, and local flood agencies need sharp peak intensities — a 25 km average misses convective storms and valley-scale flooding.
- **Why generative models, not MSE?**
  - Deterministic MSE models (U-Net) predict the **conditional mean** → smooth, blurry maps that erase extreme rain.
  - Generative ensembles (GAN, Diffusion) sample **plausible fine-scale realizations** with **calibrated uncertainty**.
- **Core hypothesis:** Generative models win on **CRPS**, **high-threshold CSI**, and **spatial power spectrum**, even if a deterministic U-Net is competitive on RMSE.

---

## Section 2: Data & Why PARDIG (3 min) — Slides 3–5

### Slide 3: Domain, Sources & Splits
- **Fixed South Korea Box:** 33.0°–39.3°N, 124.5°–130.8°E (64×64 at 0.1°, ~10 km), hourly UTC.
- **Input:** ARCO-ERA5 `total_precipitation` (0.25°, ~25 km), bilinearly interpolated to 0.1° and clipped at 75 mm/h.
- **Primary Target:** **PARDIG-NRT** (Google DeepMind, 2026) — 0.1° (~10 km), 15-min frames averaged hourly, capped at 75 mm/h.
- **Second Target (T4 Observation Check):** **RRBF-KMA** gauge-merged radar (0.5 km → 8×8 block-averaged to 4 km, 128×128 crop, Jun–Sep 2016–2023 = 32 months, zero reprojection).
- **Strict Temporal Splits (zero leakage):**
  - **Train:** 2016–2021 (all wet hours + 10% dry hours, seed 42)
  - **Val:** 2022 (1,000 wet hours — all model selection & tuning)
  - **Test:** 2023 (1,000 wet hours + all 96 hours of July 13–16 flood = **1,062 hours**, scored **once** after freeze)

### Slide 4: Why PARDIG — and Its Known Traps
- **Why PARDIG:** Globally available, gap-free 2016–2025 archive in cloud Zarr (~5 min extraction), spatially aligned with ERA5.
- **Data engineering traps we caught:**
  - PARDIG native units are `m/h` (×1000 → `mm/h`); latitude runs S→N vs ERA5 N→S (flipped & verified on July 15, 2023 00 UTC).
  - RRBF-KMA timestamps are KST (UTC+9) with radar-range no-data masks (masked loss & masked metrics).
- **Key caveat (honest limitation):** PARDIG is an **AI estimate**, not a direct rain gauge — skill is weaker over mountains and peaks are **capped at 75 mm/h**. That's why we validated against real **4 km KMA radar**.

### Slide 5: Log-Space Transform & Evaluation Contract
- **Heavy-tailed rainfall transform:** `z = log1p(mm/h) / log1p(75)` in `[0, 1]` (diffusion uses `2z - 1` in `[-1, 1]`). Always inverted to `mm/h` and clamped `>= 0` before scoring.
- **Metrics (all in mm/h, M = 10 members for generative):**
  - **RMSE / MAE / Bias** of ensemble mean
  - **Fair CRPS:** equals MAE for deterministic models → a generative model only adds value if **CRPS < U-Net MAE**
  - **CSI at 1, 5, 10 mm/h** (extreme rain detection)
  - **Radially averaged power spectrum** (spatial sharpness) & **Rank histogram** (ensemble calibration)

---

## Section 3: Method & Three Models (4 min) — Slides 6–8

### Slide 6: Fair Comparison — One Shared Backbone
- **Shared Architecture (`src/aml/backbone.py`):** 4-level U-Net (channels 32, 64, 128, 256; 64→8; GroupNorm, SiLU; **7.08M parameters**).
- **Why one backbone?** Performance differences come strictly from the **training objective**, not architecture size.
- **Baselines:**
  - **Bilinear ERA5:** interpolation floor.
  - **U-Net (T1):** deterministic MSE loss in model space (1 h on T4).
  - **U-Net + Terrain (T5 ablation):** +2 static channels (ARCO-ERA5 elevation & land-sea mask). *Visual:* `figures/t5_terrain.png`.

### Slide 7: Conditional GAN (T3)
- **Generator:** Shared `UNetBackbone(noise_inject=True)` — learned per-channel spatial noise injection at every scale.
- **Critic:** Spectral-normalized PatchGAN with **hinge loss**.
- **Mode-collapse guard (key design choice):** Plain per-sample L1 makes GANs ignore noise. Instead, we draw **4 samples per input** and apply L1 between their **ensemble mean** and the target → preserves realistic spread (`1.06 mm/h` over wet pixels vs `> 0.05 mm/h` gate).
- **Visual:** `figures/gan_test_members.png` (4 sharp, diverse members vs PARDIG).

### Slide 8: Conditional Diffusion — Direct vs. Residual (CorrDiff)
- **Shared setup (both models):** Same 7.1M U-Net backbone + timestep embedding, 1,000-step cosine schedule, `v`-prediction, EMA `0.999`, **DDIM 50-step** sampling (`M = 10`).

| | **Direct DDPM (T2)** | **CorrDiff Residual DDPM (T2b)** |
| --- | --- | --- |
| **What it generates** | Full 10 km rainfall map from scratch | Only the missing fine detail (`r = Y - U-Net(X)`) |
| **Inputs (`in_ch`)** | `[noisy map, ERA5]` (`in_ch = 2`) | `[noisy residual, ERA5, frozen U-Net]` (`in_ch = 3`) |
| **How it works** | Denoises pure Gaussian noise directly into rain | Frozen U-Net gives coarse mean; Diffusion adds sharp filaments |
| **Key trade-off** | Simpler, single-stage; leaves tiny dry-pixel drizzle | Needs frozen U-Net; **cleaner dry zeros, best CRPS & CSI@10** |

- **Bonus — Mixed Ensemble (`M = 20`, zero retraining):** Combines **10 Direct Diffusion + 10 GAN** members → beats even the MSE U-Net on RMSE (`1.7937`).
- **Visual:** `figures/t2_val_members.png` (4 Diffusion members vs PARDIG).

### Slide 9: Training Difficulty Walkthrough — Debugging the Rank-0 Drizzle Spike
- **Visual:** `figures/test_rank_hist.png` (side-by-side: GAN, Direct Diffusion, **Residual Diffusion**, Mixed)
- **1. What we noticed in generated samples:**
  - After Direct Diffusion (T2) and GAN (T3) both beat U-Net on CRPS (`0.2419` / `0.2575` vs `0.3245`) and matched PARDIG's power spectrum, we inspected their **rank histograms** — and saw a massive **~53–57% spike at rank 0** (far from uniform).
- **2. What we suspected was causing it:**
  - Most pixels in a 64×64 rainfall map are **exact `0.0 mm/h`** (dry).
  - Continuous neural network outputs mapped back through `expm1` almost never hit exact `0.0000` — they leave tiny positive drizzle (`~0.001–0.01 mm/h`) across all 10 members, pushing `truth == 0` strictly below every member → **rank 0**.
- **3. What we changed:**
  - Implemented **CorrDiff-style Residual Diffusion** (`r = z_Y - z_unet` in `[-1, 1]`, conditioned on `[X, z_unet]`). Because residuals are centered at 0, negative residuals added to `z_unet` **clamp cleanly to exact `0.0 mm/h`** on dry pixels.
- **4. How we checked whether it helped (2022 val → confirmed on 2023 test):**
  - **Calibration:** Rank-0 spike dropped by more than half: **~53% → ~22%** on both val and test.
  - **Skill & extremes:** CRPS improved further (`0.2419 → 0.2411` val; `0.3288 → 0.3267` test) and heavy-rain **CSI@10** rose (`0.0308 → 0.0365` val; `0.0201 → 0.0216` test).
  - *(Bonus debugging note on GAN: plain per-sample L1 causes mode collapse → we enforced a 4-sample mean-L1 guard and verified wet spread stayed at `1.06 mm/h >> 0.05 mm/h`.)*

---

## Section 4: Quantitative Results, Spectra & 4 km Radar (4 min) — Slides 10–11

### Slide 10: Frozen 2023 Test Results & Power Spectra — PARDIG 10 km (`n = 1,062` hours)
- **Visual:** `figures/test_spectra_all.png` next to the summary table

| Model | M | RMSE | MAE | Bias | **CRPS** | CSI@1 | **CSI@5** | **CSI@10** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bilinear ERA5 | 1 | 1.8681 | 0.5120 | -0.0263 | 0.5120 | 0.4088 | 0.1364 | 0.0360 |
| U-Net | 1 | 1.8092 | **0.4310** | -0.1896 | 0.4310 | 0.4103 | 0.0638 | 0.0011 |
| U-Net + terrain | 1 | 1.8256 | 0.4340 | -0.2197 | 0.4340 | 0.3921 | 0.0299 | 0.0007 |
| GAN | 10 | 1.8321 | 0.4994 | -0.0440 | 0.3435 | 0.4146 | 0.1067 | 0.0069 |
| Diffusion (direct) | 10 | 1.8186 | 0.4976 | -0.0483 | 0.3288 | 0.4166 | 0.1091 | 0.0201 |
| **Diffusion (residual)** | 10 | 1.8128 | 0.4942 | -0.0534 | **0.3267** | 0.4136 | **0.1199** | **0.0216** |
| **Mixed (Diff+GAN)** | 20 | **1.7937** | 0.4865 | -0.0461 | 0.3277 | **0.4314** | 0.1053 | 0.0079 |

- **Takeaways:**
  - **Residual Diffusion** cuts CRPS by **-24.2%** vs U-Net (`0.3267` vs `0.4310`), achieves **20× higher CSI@10**, and tracks PARDIG's power spectrum across all wavenumbers 1–32.
  - **Mixed M=20** beats even the MSE U-Net on **RMSE** (`1.7937` vs `1.8092`) and **CSI@1** (`0.4314`).
  - **Terrain ablation (T5):** coarse ERA5 terrain did not beat plain U-Net (`0.4340` vs `0.4310` MAE) → excluded from T2.

### Slide 11: Transfer to Real Observations — 4 km RRBF-KMA Radar (T4, 2023 Test, `n = 1,037` hours)
- **Visuals:** `figures/t4_radar_test_panels.png` + `figures/t4_radar_test_spectra.png`
- **Table:**

| Model (4 km Radar) | M | RMSE | MAE | Bias | **CRPS** | CSI@1 | **CSI@5** | **CSI@10** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bilinear ERA5 | 1 | 2.5872 | 0.7643 | -0.2474 | 0.7643 | 0.4034 | 0.1503 | 0.0512 |
| Radar U-Net | 1 | 2.6079 | **0.7153** | -0.4239 | 0.7153 | 0.3784 | 0.0658 | 0.0050 |
| **Radar Diffusion** | 10 | **2.5594** | 0.8217 | **-0.1403** | **0.5527** | 0.4005 | **0.1442** | **0.0234** |

- **Takeaway:** On real 4 km gauge-merged radar, Diffusion beats U-Net on **CRPS (-22.7%)**, **RMSE**, **Bias**, **CSI@10 (4.7×)**, and tracks the radar spectrum down to **8 km wavelength**.

---

## Section 5: Concrete Event Walkthrough & July 2023 Chungcheong Flood (3 min) — Slides 12–15

### Slide 12: What the Scores Mean in Practice — One Storm, Same Input (`2023-07-15 00:00 UTC`)
- **Visual:** `figures/slide_event_walkthrough.png` (Row 1: ERA5, U-Net, GAN mean, Diffusion (Res.) mean, PARDIG; Row 2: 4 GAN members + spread; Row 3: 4 Residual Diffusion members + spread; `+` marks each sample's peak location).
- **Given the exact same coarse ERA5 input (`6.4 mm/h` broad blob, `101 px >= 5 mm/h`; PARDIG truth: sharp SW–NE band, peak `12.9 mm/h`, `104 px >= 5 mm/h`, `8 px >= 10 mm/h`; KMA radar: `39.1 mm/h`):**
  - **U-Net (MSE):** Smears the storm into a faint blur — **peak `3.7 mm/h`**, **`0` pixels `>= 5 mm/h`**, **`0` pixels `>= 10 mm/h`**. Despite competitive RMSE, it misses the heavy-rain core completely.
  - **GAN (M=10):** Sharpens the rain band (`mean peak 15.9 mm/h`, range `8.7–23.7 mm/h`, `27.6 px >= 10 mm/h`) in one forward pass; across repeated samples, the peak shifts **`160.9 km` RMS** along the front (spread up to `~7 mm/h`).
  - **Diffusion Residual (M=10):** Produces razor-sharp SW–NE convective filaments matching PARDIG's texture (`mean peak 35.1 mm/h`, range `16.1–67.6 mm/h`, `42.9 px >= 10 mm/h`); across repeated samples, the convective core shifts **`208.1 km` RMS** along the frontal band — so the **spread map (up to `20 mm/h` std) lights up directly along the storm front** while staying `0` in dry regions.
- **Why ensemble-mean RMSE hides this:** Averaging 10 shifted convective cores drops the mean peak to `7.8 mm/h` (just like U-Net), which is why **CRPS (`-24.2%`)** and individual members matter far more than RMSE for flood warning.
- **What we learned about choosing a model:** Use **U-Net** only for fast coarse averages; **GAN** when inference speed matters (~30× faster than DDIM); **Residual Diffusion** when extreme-rain structure, CRPS, and physically localized uncertainty matter most.

### Slide 13: Multi-Hour Anatomy of the Flood (July 13–16, 2023)
- **Visual:** `figures/t6_flood_panels.png` (5 peak hours × 7 columns: ERA5, U-Net, GAN mean, Diffusion (Res.) mean, Diffusion (Res.) spread, PARDIG, 4 km KMA Radar).
- **Story:** Across all 5 peak hours, U-Net washes out the Chungcheong rain band while generative models preserve convective intensity and localize uncertainty along the front.

### Slide 14: Scoring All Models Against 4 km KMA Radar (96 Flood Hours)
- **Visual:** `figures/t6_flood_vs_radar_summary.png` + `figures/t6_flood_timeseries.png`
- **Compact Table (Chungcheong 96 h vs 4 km Radar, Peak = `119.2 mm/h`, p99 = `20.49 mm/h`):**

| Model | Grid | M | RMSE | Bias | **CRPS** | **CSI@5** | **CSI@10** | p99 | Peak (mm/h) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **RRBF-KMA Radar (truth)** | **4 km** | — | — | — | — | — | — | **20.49** | **119.2** |
| ERA5 (bilinear) | 10→4 km | 1 | 3.8216 | -0.7290 | 1.4858 | 0.1624 | 0.0671 | 9.45 | 20.1 |
| PARDIG (target) | 10→4 km | 1 | 2.8629 | -0.5404 | 0.9800 | 0.4289 | 0.2737 | 12.98 | 73.5 |
| U-Net | 10→4 km | 1 | 4.0273 | -1.0997 | 1.4785 | 0.0437 | 0.0000 | 4.88 | **9.7** |
| GAN | 10→4 km | 10 | 3.9442 | -0.8410 | 1.2285 | 0.0762 | 0.0005 | 9.29 | 37.3 |
| Diffusion (Res.) | 10→4 km | 10 | 3.9536 | -0.8272 | 1.2261 | 0.0858 | 0.0079 | 10.78 | **74.9** |
| Mixed (Diff+GAN) | 10→4 km | 20 | 3.9236 | -0.8382 | 1.2138 | 0.0597 | 0.0001 | 9.88 | 56.0 |
| Radar U-Net | 4 km | 1 | 4.0208 | -1.0288 | 1.4865 | 0.0627 | 0.0007 | 5.52 | **11.4** |
| **Radar Diffusion** | **4 km** | **10** | **3.8546** | **-0.4771** | **1.1526** | **0.1655** | **0.0261** | **15.33** | **125.4** |

### Slide 15: Breaking the 75 mm/h PARDIG Cap
- **Visual:** `figures/t6_flood_10km_vs_4km_radar.png`
- **Key insight:**
  - U-Net collapses completely under extreme rain (`9.7` / `11.4 mm/h` peak vs `119.2 mm/h` observed).
  - 10 km Residual Diffusion recovers peaks right up to PARDIG's **75 mm/h cap** (`74.9 mm/h`), showing the model learned the target faithfully — and revealing the **data ceiling** of PARDIG.
  - Training the exact same Diffusion method on **4 km KMA radar** breaks the cap (**`125.4 mm/h`** peak, **CRPS `1.1526`**, -22.5% vs Radar U-Net).

---

## Section 6: Limitations, Next Steps & References (2 min) — Slide 16

### Slide 16: Limitations, Next Steps & References
- **Limitations:**
  1. **Target bias & cap:** PARDIG is an AI estimate capped at 75 mm/h with weaker mountain skill (proved by T6 vs radar).
  2. **Single predictor:** Conditioning only on ERA5 precipitation omits wind, humidity, and CAPE/pressure fields.
  3. **Frame-by-frame:** Hourly frames are sampled independently (no temporal video/3D consistency).
  4. **Compute & sampling speed:** 50-step DDIM is ~30× slower than GAN at inference (though GAN trades away some CRPS & spectrum sharpness).
- **Next steps:** Multi-variable ERA5 conditioning, high-resolution DEM (not coarse ERA5 topography), consistency/distilled diffusion for 1–4 step sampling, and temporal conditioning.
- **References:**
  - Shalev et al., *PARDIG*, arXiv:2611.13941 (2026) · Ryu et al., *RRBF-KMA*, essd-2026-302
  - Hersbach et al., *ERA5* (2020) · Glawion et al., *spateGAN-ERA5* (2025) · Mardani et al., *CorrDiff* (2024) · Ravuri et al., *DGMR* (2021)

---

## Section 7: Questions (2 min) — Slide 17
- **Slide 17:** Thank you & Questions (show `notebooks/final.ipynb` reproducibility summary: 74 CPU unit tests, self-contained Colab T4 notebook verified on a fresh runtime in `< 30 min`).
<!-- done -->
