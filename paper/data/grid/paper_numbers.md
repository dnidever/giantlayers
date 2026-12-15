# GiantLayers grid, convergence and emulator numbers for the paper

Compiled 2026-12-13 from Tempest (`~/giantlayers-atmos`) and the Mac. Sources are the run summaries, `full_table.txt` files, status files,
inventories and emulator reports named below. "unknown" marks anything I could not verify from those files.
Convergence criterion throughout: max|ΔT| < 0.5 K between iterations (the `--tolerance` default). It was never relaxed to get a model through.

Updated 2026-12-15 with the final convergence results: every one of the 134,865 grid points is converged
(sections 0, 1.4, 1.5 and 1.6), and 759 of the 844 cool-core points that had converged only at a raised mass are
now at 1 M☉ (1.5). The cool-corner full-emulator results are in section 2.

## 0. Grid totals

| part | Teff (K) | log g | points | converged | not converged |
|---|---|---|---|---|---|
| cool core | 2800–4000 | −0.5–1.5 | 85,050 | 85,050 | 0 |
| HGE extension | 3400–5500 | 0–3 (HGE band) | 49,815 | 49,815 | 0 |
| total | | | 134,865 | 134,865 (100%) | 0 |

- Abundance axes for both parts: [M/H] −2.5…+1.0 (0.25 steps), [α/M] −1…+1 and [C/M] −1…+1 (0.25 steps).
- Duplicate parameter sets among converged models: 0.
- Masses:
  - HGE extension: all 1 M☉.
  - Cool core: 84,965 at 1 M☉ and 85 at a raised mass (12 at 1.5, 9 at 2, 27 at 3, 37 at 5 M☉). Before the 1 M☉ rerun, 844 were at a raised mass. See 1.5.
- Geometry: all spherical.
- Code commits by number of models:
  - cool core: e950a5f 60,092; 59566f9 11,007; 9cfe000 9,480; 7e484bf 2,144; 44cd93f 761 (the 1 M☉ reruns, f57467 and f45122); e2eabf0 738; 5a725d5 563; 368a61a 171; 9239e9f 74; 9aeea58 11; 9f7ac73 9;
  - extension: e950a5f 49,815.

  These are from `grid/summary.txt`. See `coolcore_provenance.csv`.

## 1. Escalation ladder

All final-campaign runs used one recipe, then fixed rescue options in order, stopping at the first that converged:
- **Step 1:** default solver, start from the start-guess emulator (v1 for the campaigns with code e950a5f), and gravity continuation when the first attempt fails.
- **Step 2a:** `--radius-relax 0.1` (60 iterations).
- **Step 2b:** `--anderson 4` (60 iterations).
- **Step 2c:** `--newton-relax 0.5` (100 iterations).

Per-step counts are in `rescues_by_step.csv`.

### 1.1 HGE extension (49,815 points)
- **Pilot:** 999 of 1,000 converged, at 171.8 core-hours. e0985 was rescued by 2a (53 iterations).
- **Full run** (e950a5f):
  - 48,810 run; 48,747 converged; 9,442 core-hours.
  - 48,737 converged at the first attempt. Gravity continuation was used by 73, and 10 of those converged.
  - Converged models took a median of 6 iterations (p90 10, p99 22) and a median of 0.163 core-hours (p90 0.268).
  - 5 points were not run on Tempest. All 5 converged on the Mac with default options: 1.8 core-hours, median 6 iterations.
- **Rescues of the 63 failures:**
  - 4 were first tried with 2a on the Mac: 2 converged, 9.1 core-hours.
  - The other 61 went through the ladder on Tempest:

    | step | tried | converged | core-hours | median iterations of the converged |
    |---|---|---|---|---|
    | 2a | 61 | 5 | 182.7 | 57 |
    | 2b | 56 | 55 | 12.3 | 8 |
    | 2c | 1 | 1 | 0.3 | 13 |

    These core-hours are wall × 2 threads, from the status files; Slurm accounting gave 188.7 core-hours for the job.
  - Result: all 61 converged.
- **Final:** 49,815 of 49,815 (100%).
- **Note for the text:** Anderson mixing (2b) rescued 55 of 56 at a median of 8 iterations, about 0.2 core-hours each. Radius relaxation (2a) rescued only 5 of 61 and cost 15 times more. In hindsight 2b should come first. Unknown: how many of the 5 that 2a rescued would also have converged with 2b.

### 1.2 Cool core, final campaign (e950a5f)
- **Pilot:** 1,000 of 1,000, at 185.6 core-hours.
- **Full run:**
  - 59,094 run; 59,079 converged; 10,532.9 core-hours.
  - 59,010 converged at the first attempt. Continuation was used by 84, and 69 of those converged.
  - Converged models took a median of 6 iterations (p90 9, p99 18) and a median of 0.165 core-hours (p90 0.229).
- **The 15 failures** ("the 15 cool-core holes"):

  | step | tried | converged | core-hours | median iterations of the converged |
  |---|---|---|---|---|
  | 2a | 15 | 2 | 27.4 | 52.5 |
  | 2b | 13 | 5 | 17.1 | 9 |
  | 2c | 8 | 6 | 9.9 | 47.5 |

  13 of 15 converged, at 54.4 core-hours.
- **The two left:**
  - f45122: 3100 K / log g 1.0 / [M/H] −1.75 / [α/M] −1.0 / [C/M] −0.25
  - f57467: the same, with [M/H] −1.5
- Both oscillated at the top of the convective zone (the oscillating layer k equals the convective boundary k0: k = 10–14 and 26–27). The flux error stayed at 0.2–0.4.
- The 2a, 2b and 2c iterates differed by only 0.3 and 0.7 K in T. The solver was cycling between nearly identical structures, not diverging.

### 1.3 Cool core, earlier campaigns
- 25,969 converged models in the cool core come from earlier campaigns (Dec 2–8) with older code. See `coolcore_provenance.csv`, which counts models by source folder and commit.
- Per-stage attempt counts for those campaigns: unknown here. They are not in a single summary, and only the final converged inventory was used.

### 1.4 The last two cool-core models (code 44cd93f; capped at 50 core-hours)
Eight strategies were run per model, at the same 0.5 K criterion:
- emulator v2 start, with:
  - Anderson 6 and Newton relaxation 0.4;
  - Anderson 8 with β = 0.5;
  - Newton relaxation 0.3 (200 iterations);
  - Eddington-factor damping 0.5, Newton relaxation 0.5 and Anderson 4;
- start from the converged [α/M] −0.75 neighbour, with Anderson 4;
- a chain through [α/M] −0.875, with Anderson 4;
- start from a converged [M/H] neighbour, with Newton relaxation 0.5;
- start from the mean of the failed a, b and c iterates, with Anderson 4 and Newton relaxation 0.5.

Results:
- **f57467 converged in 5 of 8 strategies.** All 5 used the emulator v2 start, or the [M/H]-neighbour start with damped Newton steps:

  | strategy | iterations | wall time |
  |---|---|---|
  | Eddington damping + Newton 0.5 + Anderson 4 | 6 | 396 s |
  | Anderson 6 + Newton 0.4 | 7 | 436 s |
  | Anderson 8, β 0.5 | 9 | 609 s |
  | Newton 0.3 | 9 | 537 s |
  | [M/H] neighbour + Newton 0.5 | 11 | 610 s |

  Each took about 0.2–0.35 core-hours. The earlier retries (2a, 2b, 2c) had all started from the v1 emulator. The v2 start (first max|ΔT| 13.6 K) avoided the convective-boundary cycle altogether.
- **f45122:** none of the 8 strategies converged (49.5 core-hours in all). See 1.6 for how it was finally converged.

### 1.5 The 844 raised-mass cool-core models
- Each had one attempt at 1 M☉:
  - code 7e484bf (cap_rerun, finish_ladder) or 9aeea58 (sph_rerun);
  - 60 iterations;
  - start interpolated (inverse-distance weighting) from start grid v3;
  - gravity continuation on;
  - no radius relaxation, Anderson mixing or damped Newton, and no emulator start.
- When that failed, they were retried at 1.5, 2, 3 and 5 M☉ in turn, and kept at the first mass that converged.
- How the 1 M☉ attempts ended:
  - cap_rerun and finish_ladder (432): out of iterations at max|ΔT| ~10–45 K. About 72% were oscillating over the last 10 iterations; 28% had stalled.
  - sph_rerun (303): 278 crashed with "depth scale collapsed" (the spherical radius scale went to zero or negative); 25 ran out of iterations.
- Where they are: nearly all at log g −0.5 or 0, most metal-rich and carbon-rich.
- **Rerun at 1 M☉** (code 44cd93f, 0.5 K criterion unchanged; the original higher-mass model is kept wherever no 1 M☉ model converged):

  | stage | models | converged at 1 M☉ | core-hours |
  |---|---|---|---|
  | pilot, ladder s → a → b → c (stopped at the 70 core-hour cap) | 30 | 17 (16 at s, 1 at a) | 70 |
  | full rerun of the other 814 plus the 13 pilot leftovers | 827 | 610 | 2,969 |
  | mass continuation of the failures | 217 | 132 | 1,308 |
  | **total** | **844** | **759 (89.9%)** | **4,347** |

  - Ladder of the full rerun: s = default with the v2 emulator start (60 iterations, gravity continuation), then (order
    changed during the run as the rescue rates became clear) b = Anderson 4, c = damped Newton 0.5 (100 iterations),
    a = radius relaxation 0.1. Final order for the last tasks: s, then c only.

    | step | tried | converged | core-hours | median iterations of the converged |
    |---|---|---|---|---|
    | s (default, v2 start) | 814 | 435 | 1,147.5 | 35 |
    | c (damped Newton 0.5) | 370 | 145 | 920.5 | 93 |
    | b (Anderson 4) | 266 | 22 | 517.4 | 39.5 |
    | a (radius relaxation 0.1) | 187 | 8 | 383.5 | 53 |

    For this group, unlike the extension retries, Anderson mixing rescued few (8%) and damped Newton most (39%).
  - **Mass continuation:** start from the point's own converged higher-mass model and step the mass down to 1 M☉,
    each step started from the previous converged structure (default, then Anderson 4, then damped Newton 0.5).
    Test (10 models): 5 → 3 → 2 → 1.5 → 1.25 → 1.1 → 1.0 M☉. Batches 1 and 2 (207 models): finer steps
    4 → 3 → 2.5 → 2 → 1.75 → 1.5 → 1.25 → 1.1 → 1.0 M☉. 1,396 step attempts (983 default, 214 Anderson, 199 damped
    Newton). Steps converged / tried by target mass: 4.0 43/95, 3.0 39/78, 2.5 83/120, 2.0 81/129, 1.75 117/166,
    1.5 114/180, 1.25 151/250, 1.1 138/205, 1.0 132/173. Converged at 1 M☉ by original mass: 1.5 M☉ 42/54, 2 M☉ 36/45,
    3 M☉ 32/59, 5 M☉ 22/59. About 6 core-hours per model.
  - **Final, all 844, by the mass they had needed before:**

    | original mass | points | now at 1 M☉ |
    |---|---|---|
    | 1.5 M☉ | 359 | 347 (97%) |
    | 2 M☉ | 185 | 176 (95%) |
    | 3 M☉ | 179 | 152 (85%) |
    | 5 M☉ | 121 | 84 (69%) |

  - **The 85 still at a raised mass** (37 at 5, 27 at 3, 9 at 2, 12 at 1.5 M☉): 84 at log g −0.5 (one at log g 1.5),
    Teff 3200–4000 K (mostly 3300–3800 K), [M/H] ≥ +0.5 for 81, [C/M] ≥ +0.75 for 80. In this corner the radiative
    acceleration in the failed runs reaches several times gravity (g_rad/g 4–9 in the oscillating runs examined). Whether
    a hydrostatic 1 M☉ solution exists there is unknown. List: `raised_mass_points.txt`.
- Net effect on the grid: cool core 85,050 points, of which 84,965 at 1 M☉ and 85 at 1.5–5 M☉ (flagged by the mass
  in the file name and in the inventory).

### 1.6 The last cool-core model, f45122 (code 44cd93f)
- Neighbour f57467 ([M/H] −1.5) converged in 1.4. For f45122, eight continuation paths were run together (60 core-hour cap):
  [M/H] from −1.5 down (0.05 and 0.025 dex steps) and from −2.0 up; mass from 1.5 and 1.25 M☉ down to 1.0; Teff
  3150 → 3125 → 3110 → 3100 K (from the emulator start); Teff combined with [M/H] from f57467; log g 1.1 → 1.05 → 1.0.
- **Converged: Teff continuation.** 3150 K (6 iterations), 3125 K (5), 3110 K (23), each from the previous structure,
  then the standard model at 3100 K: the default step and Anderson mixing kept oscillating at the top of the
  convection zone (max|ΔT| flipping 8 ↔ 15 K at k = 24–26), and damped Newton (0.5) converged in 27 iterations, final
  max|ΔT| 0.34 K. 1 M☉, spherical, standard physics; criterion unchanged.
- The other paths were stopped once it converged (about 41 core-hours used in all). At that point the [M/H] paths had
  reached −1.6 (0.05 steps) and −1.575 (0.025 steps) from above and −1.85 from below.
- **Result: all 134,865 grid points converged.**

## 2. Emulators

- **Common features:**
  - Inputs, 9 features: log Teff, log g, [M/H], [α/M], [C/M], log C/O, a tanh step feature, a source flag (1 = GiantLayers, 0 = MARCS) and a plane-parallel flag.
  - SiLU MLP, trained with PyTorch, weighted MSE loss, OneCycle learning-rate schedule, batch 4096, peak learning rate 2e-3.
  - GiantLayers models are weighted 5, MARCS models 1.
- **Start-guess emulators v0, v1 and v2:** 9 → 256 → 256 → 256 → 71 outputs, T/Teff on a 71-point log τ grid; 400 epochs.
- **Full emulator v0:** 9 → 512 ×4 → 2,521 outputs: 45 depth columns × 56 lgTauR points, plus log R. Pturb is constant and not fitted. 600 epochs.
- **Test design:** every version was scored on models it never saw. Whole (Teff, log g) nodes were held out, which tests interpolation between nodes and not just memorization.

| version | GiantLayers / MARCS training models | held-out nodes | held-out models | median / p90 RMS ΔT, log τ −4…0 (K) | baseline on the same models |
|---|---|---|---|---|---|
| v0 | 21,784 / 374,661 | 6 cool | 3,172 | 8.8 / 21.3 | IDW start grid 77.0 / 131.6 |
| v1 | 77,758 / 374,703 | same 6 | 7,290 | 4.6 / 11.6 | IDW 49.6 / 144.9 |
| v2 (shipped) | 120,224 / 376,011 | 12 (6 cool + 6 extension) | 7,290 cool | 4.6 / 10.8 | linear 23.4 / 49.8; IDW 49.6 / 144.9 |
| v2 | | | 7,289 extension | 1.6 / 3.0 | linear 4.4 / 11.7; IDW 8.9 / 24.8; v1 8.9 / 36.3 |
| full v0 (shipped) | 120,224 / 376,011 | same 12 | 14,579 | T: 2.6 / 8.8 at log τ −1…1 | linear 3.2 / 18.1 |

- v2 median RMS by held-out node: see `emulator_by_node.csv` (cool nodes 1.3–8.0 K; extension nodes 1.5–1.7 K).
- MARCS models (2% sample, scored as MARCS): v2 median 3.2 K, p90 7.3 K.
- **Iteration and cost gain** (140 production runs, 20.4 core-hours, all converged):
  - Starting from v2 instead of v1: mean 5.8 vs 6.3 iterations; first-iteration max|ΔT| 33 vs 59 K.
    - Extension nodes: 5.3 vs 6.5 iterations; 5.19 vs 5.73 core-hours.
    - Cool core: 6.3 vs 6.1, no gain.
  - Starting from the full emulator: 6.2 iterations, the same core-hours as v2.
  - Gain versus the old IDW start, measured with the same test: unknown. The paper's earlier number is 6–8 iterations from IDW vs 12 from the template.
- **Full emulator v0, per-column error vs linear interpolation** (median / p90 of |emulated − true|; `emu_full_v0/report.txt` has all 45 columns):
  - T (K): emulator wins above log τ = 1; linear interpolation wins at log τ 1…2 in the median but has a much worse p99 (163 K vs 56 K).

    | log τ range | emulator | linear |
    |---|---|---|
    | −5…−3 | 4.5 / 16.7 | 9.8 / 50.6 |
    | −3…−1 | 2.3 / 8.8 | 6.0 / 41.5 |
    | −1…1 | 2.6 / 8.8 | 3.2 / 18.1 |
    | 1…2 | 9.3 / 27.2 | 4.3 / 19.4 |

  - Pe (dex): −5…−3 0.020 / 0.085 vs 0.030 / 0.21; −1…1 0.0086 / 0.028 vs 0.0085 / 0.032.
  - Pg, Density and RHOX (dex): about 0.004–0.01 median above log τ = 1, better than linear in the upper layers, slightly worse deep.
  - Molecular partial pressures, typical median 0.01–0.05 dex. H₂O, C₂H₂, HCN and C₃ have heavy tails at log τ > 1 for both the emulator and linear interpolation.
  - Radius: median relative error 3.4% (linear 6e-6, because R follows from g at fixed mass). The `predict()` API therefore returns R = sqrt(G M☉ / g), not the network output.
  - Consistency, median: EOS residual 0.0018; hydrostatic 0.019; optical depth 0.022. True models: 0.0002 / 0.007 / 0.012; linear: 0.0006 / 0.008 / 0.020.

### 2.1 Full emulator v1: cool-corner network (2026-12-14)
- Three trials against v0 on the same 12 held-out nodes (median / p90 RMS ΔT over log τ −4…0, K):

  | network | < 3300 K | 3300–4000 K | ≥ 4000 K |
  |---|---|---|---|
  | v0 (512 × 4, 600 epochs, all models) | 6.4 / 16.7 | 2.59 / 4.98 | 2.9 / 5.53 |
  | a: 768 × 5, 600 epochs, cool weight × 4 | 6.8 / 13.9 | 4.79 / 10.4 | 5.67 / 11.7 |
  | b: 1024 × 6, 1000 epochs, cool weight × 10 | 8.46 / 16.2 | 9.33 / 18.1 | 9.39 / 17.2 |
  | c: 512 × 5, 2000 epochs, Teff ≤ 3800 K only (235,620 models) | 4.73 / 11.0 | 1.91 / 3.76 (3300–3800 K) | n/a |

- v1 = network c below 3400 K, v0 above 3700 K, outputs blended linearly in Teff between. Max |Δlog| of Pe, Density,
  RHOX below 3300 K: median 0.082 dex (v0 0.11).
- SynSpec Test A (same 100 held-out models), normalized-flux RMS, median (p90 / max):

  | Teff | v0 | v1 | linear interpolation |
  |---|---|---|---|
  | 2900–3200 K (41) | 0.0029 (0.0111 / 0.0205) | 0.0016 (0.0052 / 0.0114) | 0.0038 (0.0126 / 0.0191) |
  | 3600–3900 K (18) | 0.0005 (0.0017 / 0.0024) | 0.0004 (0.0014 / 0.0021) | 0.0006 (0.0016 / 0.0031) |
  | 4000–5250 K (41) | 0.0004 (0.0007 / 0.0020) | 0.0004 (same network) | 0.0005 (0.0013 / 0.0031) |
  | all 100 | 0.0007 (0.0043 / 0.0205) | 0.0006 (0.0032 / 0.0114) | 0.0012 (0.0088 / 0.0191) |

  Cool models: v1 beats v0 in 30 of 41 and linear interpolation in 32 of 41 (v0: 21). Worst remaining cases are
  3000–3100 K, log g 0: v1 up to 0.011 where linear interpolation gives 0.004–0.007.
- The final network c (trained on all models ≤ 3800 K) is packaged locally as `atmos_full_emulator_cool.npz`
  (retrained on the final grid, see 2.2); `FullEmulator` blends it in automatically.

### 2.2 Retrained on the final grid (2026-12-15): the networks shipped in giantlayers 0.2.0
- Training set: every converged 1 M☉ GiantLayers model of grid v1, 134,780 (cool core 84,965, extension 49,815;
  the 85 raised-mass points excluded, the 759 new 1 M☉ models in place of their higher-mass versions, plus the 61
  extension retries, f57467 and f45122), and the same 383,701 MARCS models. Same architectures, epochs and held-out
  nodes as before (start guess 9 → 256×3 → 71, 400 epochs; main 512×4, 600 epochs; cool 512×5, 2,000 epochs,
  Teff ≤ 3800 K). Code 44cd93f + `train_v7.sbatch`; index `emulator_idx/full_idx_v7/`.
- **Start-guess emulator v3 vs v2** (held-out nodes; median / p90 RMS ΔT over log τ −4…0; p99 of max|ΔT|):

  | test set | v2 | v3 |
  |---|---|---|
  | 6 cool-core nodes (7,290 models) | 4.6 / 10.8 K; 95 K | 4.0 / 9.3 K; 81 K |
  | 6 extension nodes (7,290) | 1.6 / 3.0 K; 56 K | 1.4 / 2.6 K; 39 K |
  | 2% random MARCS (≈7,690) | 3.2 / 7.3 K | 2.9 / 6.4 K |

  By cool node (v2 → v3): 2900/0.0 3.6 → 3.1; 3000/0.0 5.1 → 4.5; 3100/0.0 6.7 → 6.8; 3100/0.5 4.3 → 3.6;
  3200/0.0 8.0 → 6.2; 3900/1.0 1.3 → 1.2 K. Extension nodes 1.5–1.7 → 1.2–1.6 K.
- **Full emulator main network, retrained vs v0** (14,580 held-out models; T median / p90 / p99, K):

  | log τ | v0 | retrained |
  |---|---|---|
  | [−5, −3) | 4.47 / 16.7 / 51.5 | 3.70 / 12.1 / 34.2 |
  | [−3, −1) | 2.33 / 8.84 / 33.9 | 1.92 / 7.16 / 18.0 |
  | [−1, 1) | 2.58 / 8.77 / 21.3 | 1.98 / 6.87 / 15.1 |
  | [1, 2] | 9.29 / 27.2 / 55.5 | 7.07 / 20.8 / 45.6 |

  Every column improves in every depth range; median errors of Pe, Density, KappaRoss and the partial pressures fall by
  about 20–25%.
- **Cool network, retrained vs 2.1** (held-out, median / p90 / p99 RMS ΔT): < 3300 K 4.73 / 11.0 / 28.1 → 4.04 / 7.82 /
  18.2 K; 3300–3800 K 1.91 / 3.76 / 6.92 → 1.53 / 2.77 / 4.63 K. Max |Δlog| of Pe, Density, RHOX below 3300 K:
  median 0.082 → 0.074 dex.
- **SynSpec Test A** (same 100 held-out models), normalized-flux RMS vs the real model, median (p90 / max):

  | Teff | v0 | v1 (v0 + cool) | retrained main | **retrained main + cool (0.2.0)** | linear |
  |---|---|---|---|---|---|
  | 2900–3200 K (41) | 0.0029 (0.0111 / 0.0205) | 0.0016 (0.0052 / 0.0114) | 0.0030 (0.0067 / 0.0086) | **0.0014 (0.0034 / 0.0043)** | 0.0038 (0.0126 / 0.0191) |
  | 3600–3900 K (18) | 0.0005 (0.0017 / 0.0024) | 0.0004 (0.0014 / 0.0021) | 0.0005 (0.0011 / 0.0013) | **0.0003 (0.0010 / 0.0011)** | 0.0006 (0.0016 / 0.0031) |
  | 4000–5250 K (41) | 0.0004 (0.0007 / 0.0020) | 0.0004 (0.0007 / 0.0020) | 0.0002 (0.0008 / 0.0023) | **0.0002 (0.0008 / 0.0023)** | 0.0005 (0.0013 / 0.0031) |
  | all 100 | 0.0007 (0.0043 / 0.0205) | 0.0006 (0.0032 / 0.0114) | 0.0007 (0.0053 / 0.0086) | **0.0006 (0.0023 / 0.0043)** | 0.0012 (0.0088 / 0.0191) |

  The final networks beat v1 in 68 of 100 models (26 of 41 cool ones); 9 are worse by more than 0.001. The worst
  model is now 0.0043 (v1 0.0114, v0 0.0205); the remaining worst cases are 2900–3100 K, log g 0 (0.0034–0.0043),
  where linear interpolation gives 0.0027–0.0126.
- Packaged in `src/giantlayers/data/`: atmos_emulator.npz (start-guess v3, 615,424 bytes), atmos_full_emulator.npz
  (main, 8.4 MB), atmos_full_emulator_cool.npz (cool, 9.4 MB). giantlayers 0.2.0.

## 3. SynSpec tests

**Setup**
- Pipeline: `~/hge-synspec` (synth.py), APOGEE band 15,140–16,960 Å, Gaussian R = 22,500, normalized by the synthetic continuum.
- DR17 line lists and DR17 microturbulence (2.338 − 0.4343 log g).
- 916 spectra, 19 core-hours.

**Test A** (100 held-out GiantLayers models at the 12 held-out nodes; full-emulator hold-out network, source = 1, vs linear interpolation between GiantLayers nodes)
- Median (p90) RMS of the flux difference:

  | Teff band | n | emulator | linear |
  |---|---|---|---|
  | 2900–3200 K | 41 | 0.0029 (0.0111) | 0.0038 (0.0125) |
  | 3600–3900 K | 18 | 0.0005 (0.0017) | 0.0006 (0.0016) |
  | 4000–4500 K | 24 | 0.0004 (0.0007) | 0.0005 (0.0012) |
  | 4750–5250 K | 17 | 0.0003 (0.0007) | 0.0003 (0.0013) |

- Overall median: 0.0007 (emulator) vs 0.0012 (linear). The emulator is better in 59 of 100 models.
- Worst cases: 3000–3100 K, log g 0, metal-rich or carbon-rich. There the emulator RMS is 0.017–0.021 vs about 0.004 for linear interpolation.
- Share of the squared difference by line group:
  - cool models: H₂O 31%, C₂+FeH 25%, CN 21%;
  - hotter models: atoms 40–56%.
- Per-node values: `emulator_by_node.csv`.

**Test B** (Arcturus-like: 4250 K, log g 1.5, [M/H] −0.5, [α/M] +0.25)
- MARCS s4250_g+1.5…z-0.50_a+0.25 vs the converged GiantLayers model at that node:
  - RMS difference 0.0009, max 0.005.
  - 47% of the squared difference from CO, 41% from atoms.
  - The largest differences are at the CO bandheads: 15,775, 15,978, 16,185, 16,397 and 16,613 Å.
- Full emulator source = 0 (MARCS-like) vs source = 1 (GiantLayers-like): RMS 0.0006, max 0.0029.

## 4. The MARCS deep-layer jump
- **What:** in some APOGEE MARCS models the deepest depth point (log τ_R = +2) is much hotter than the trend of the layers above. "Jump" here means T(+2) minus the linear extrapolation from log τ = 1.6 and 1.8.
- **Extension:**
  - 47,981 paired MARCS models checked: 113 jump by more than 300 K, 93 by more than 1000 K, 31 by more than 2000 K.
  - Size of the >1000 K jumps: median 1,803 K, max 2,769 K. For example, s5500_g+2.5 z+1.00 a+1.00 c−1.00 has T(+1.8) 11,237 K and T(+2) 14,532 K.
  - All 93 are [M/H] +0.75 or +1.0, spread over 4250–5500 K and log g 0–2.5.
  - For all models, the jump has median −1.6 K and p99 33.7 K.
- **Cool core:** 59,094 paired MARCS models checked: 63 jump by more than 300 K, 19 by more than 1000 K. The largest is 1,407 K. The five largest are all 3900–4000 K, log g −0.5, [M/H] +0.75 to +1.0; the parameter spread of the rest is unknown.
- **Diagnosis (corrected 2026-12-15):** not only MARCS. Since the default g_rad cap changed from 0.95 g to 0.5 g
  (PR #8, 7e484bf / 5d32114, 2026-12-07), GiantLayers models in the same metal-rich corner jump at their deepest step too
  (see 4.1). The earlier statement that the GiantLayers models are smooth there was wrong for the models computed after
  that change, which includes the whole extension (e950a5f). The cause inside MARCS is unknown.
- **Effect on the statistics:**

  | part | statistic | all models | without jump models |
  |---|---|---|---|
  | extension | max\|ΔT\| median / p90 / p99 / max (K) | 48 / 102 / 339 / 2,143 | 48 / 99 / 331 / 958 |
  | cool core | max\|ΔT\| p99 (K) | 440 | 438 |

  RMS over log τ −4…0 is unaffected. These models are counted per node in `gl_minus_marcs_by_node.csv` (column n_marcs_deep_jump_gt1000K), and their file names are in `marcs_deep_jump_files.txt`.

### 4.1 The deep-layer jump in GiantLayers models (2026-12-15)
- **Released grid v1 scan** (every model; jump = T(+2.0) − T(+1.8) > 1000 K and > 2.5 × [T(+1.8) − T(+1.6)]):
  85 of 134,865 models.
  - Cool core 32, all log g −0.5, 3750–4000 K, [M/H] +0.5 (4), +0.75 (12), +1.0 (16). By code: e950a5f 15, 44cd93f 8, 59566f9 5, 7e484bf 3,
    e2eabf0 1.
  - Extension 53 (all e950a5f): log g 0 (10), 0.5 (12), 1.0 (5), 1.5 (8), 2.0 (9), 2.5 (9); [M/H] +0.75 (9), +1.0 (44).
  - For all models the last step has median 207 K, p99 397 K, max 2,748 K; the ratio to the previous step has p99 1.07.
- **Bisect** on the paper validation model s5500 g+0.0 [M/H] −0.5 (args of paper-v0.1, `--start-grid none`, 40 iterations),
  at every main merge from paper-v0.1 to 0.2.0. T at log τ 1.4 / 1.6 / 1.8 / 2.0 (MARCS 8,876 / 9,115 / 9,340 / 13,920 K):

  | code | T (K) | last step |
  |---|---|---|
  | 4bd2d8e (paper-v0.1), 90d2397, efd76a6, f628f8f, bddcc08, 9cfe000 | 8,910 / 9,135 / 9,408 / 9,795 | 387 K |
  | 7e484bf (PR #8), fca1bcb, e950a5f, 3d62b81, 9cb2858, 17f8465, ceaab6b (0.2.0) | 9,090 / 9,352 / 9,992 / 13,881 | 3,889 K |

- **Cause confirmed:** the 0.2.0 code with `--geff-min 0.05` (the old 0.95 g cap) gives 8,910 / 9,134 / 9,408 / 9,795 K,
  identical to paper-v0.1; with `--geff-min 0.95` (cap 0.05 g) the jump is larger (12,256 / 14,991 K at 1.8 / 2.0).
  The log reports g_rad/g 13.65 with the 0.5 g cap and 2.04 with the old one. So the 0.5 g cap binds in the deepest,
  radiation-pressure-dominated layers of these models, not only in the outer layers (log τ ≲ −2.5) it was meant for.
  The upper layers are unaffected (T(−4) 3,729 K both ways).
- **Release code vs grid:** 10 extension points where MARCS jumps, recomputed at ceaab6b (0.2.0) and at 17f8465
  (main before the merge), with the extension run's settings: T at log τ 1.6 / 1.8 / 2.0 equals the grid's e950a5f
  model within 1 K in all 10. So 0.2.0 reproduces the grid; it does not introduce or remove the jump.
- Not explained: 6 flagged cool-core models are from 59566f9 and e2eabf0, which are not descendants of 7e484bf.
- Cost: 16 core-hours (bisect 13 runs, recompute 20 runs, cap test 2 runs). Files: Tempest `runs/jumpcheck/`,
  `grid_release_src/jumpscan.py`.

### 4.2 Cap fix, reruns and conclusion (2026-12-15)
- **Code fix (0.2.1):** the effective-gravity floor is now `--geff-min` (0.5, i.e. g_rad ≤ 0.5 g) above log τ_R = 0 and
  `--geff-min-deep` (0.05, i.e. g_rad ≤ 0.95 g) below, linear over 0.5 in log τ; `--geff-min-deep 0.5` gives 0.2.0.
  `--geff-retry` (PR 14) still retries a failed spherical model with 0.05 at every depth. The s5500 g+0.0 [M/H] −0.5
  validation model with the fix: 15 iterations, T(1.4 / 1.6 / 1.8 / 2.0) = 8,910 / 9,135 / 9,408 / 9,795 K, identical to paper-v0.1.
- **Wider scan of grid v1** (deepest step d = T(+2.0) − T(+1.8), previous step d′; normal d/d′ has median 0.96, p99 1.07):

  | cut | models | cool core | extension |
  |---|---|---|---|
  | d > 1000 K and d > 2.5 d′ | 85 | 32 | 53 |
  | d > 700 K and d > 2.0 d′ | 158 | 81 | 77 |
  | d > 500 K and d > 1.5 d′ | 265 | 144 | 121 |
  | d > 300 K and d > 1.2 d′ | 485 | 237 | 248 |

- **Rerun of the 265 with the fix, started from each grid model** (code 145491e, 0.5 K): 261 converged (all at the default
  step), 4 ran out of time. Max |ΔT| vs the grid model: log τ −5…0 median 0.1 / p90 3.3 / max 15.4 K; 0…0.5 max 0.2 K;
  0.5…1.6 median 53 / max 238 K; at +2.0 median 387 / max 1,618 K. Max |Δ log Pg| 0.052. Jumps remaining: 81 of 83
  under the strict cut, 179 of 261 under the wide cut (median deepest step 1,279 → 839 K).
- **Control: 40 random unaffected models** rerun the same way: all converged; max |ΔT| median 0.2 K; three exceed 5 K
  (7.2 K at log τ −5; 10.9 K at 1.4; 89.6 K at 1.6 in t3800 g−0.5 [M/H] +0.75 [C/M] +1.0); no new jumps.
- **Fresh-start test** (5 still-jumping points, emulator start, code 36a05ef, 1 M☉, 0.5 K; T at log τ 0.5 / 1.6 / 1.8 / 2.0):

  | point | grid | fresh start | deepest step grid → fresh |
  |---|---|---|---|
  | e0101: 5500 / 2.5 / +1.0 / +1.0 / 0.0 (ext., 7 it) | 7270 / 10728 / 11300 / 13016 | identical | 1,716 → 1,716 K |
  | t4000 g−0.5 +0.75 +0.75 +0.5 (core, 59566f9 model; 36 it) | 5341 / 8841 / 9294 / 10926 | identical | 1,632 → 1,632 K |
  | t3750 g−0.5 +1.0 +0.25 +1.0 (core; 25 it) | 5199 / 8826 / 9518 / 10921 | 5199 / 8719 / 9180 / 10507 | 1,403 → 1,327 K |
  | x00788: 4250 / 0 / +0.75 / +1.0 / −0.5 (ext.; 29 it) | 5631 / 9224 / 9910 / 11747 | 5631 / 9063 / 9452 / 10704 | 1,837 → 1,252 K |
  | t3900 g−0.5 +1.0 +0.5 +0.5 (core) | 5239 / 8916 / 9624 / 11156 | not finished in 18 min | — |

  Above log τ 0.5 the fresh models match the grid within 4 K.
- **Conclusion:** in most of these metal-rich, low-gravity models the step at the deepest point is not caused by the
  start or by the g_rad cap (it is present with the old cap and in models computed before the cap change); it is how
  the solution behaves at the inner boundary there, as in MARCS at the same points. It affects only log τ > 0.5. The
  cap did cause it in cases like s5500 g+0.0 [M/H] −0.5, which 0.2.1 fixes. Grid v1 is kept as released; the models
  are listed in the release's `deep_step_models.txt` and described in its README.
- **Cost:** reruns 107 core-hours (over the 60 approved: the guard read zero), fresh-start test 2.5 core-hours.

## 5. GiantLayers − MARCS (converged models paired with a converged spherical MARCS model at the same point)
- **RMS ΔT over log τ −4…0, median / p90:**
  - extension (48,042 models): 11.2 / 31.4 K;
  - cool core (59,079): 14.5 / 100 K.
- **max|ΔT| p90 by log g, without the jump models:**

  | part | log g | p90 max\|ΔT\| (K) | mean ΔT at log τ = +1 (K) |
  |---|---|---|---|
  | cool core | −0.5 | 374 | +7 |
  | cool core | 0 | 268 | +15 |
  | cool core | 0.5 | 261 | +14 |
  | cool core | 1 | 254 | +10 |
  | cool core | 1.5 | 251 | +5 |
  | extension | 0–1.5 | 46–61 | +26 to +31 |
  | extension | 2 | 216 | +18 |
  | extension | 2.5 | 155 | +21 |
  | extension | 3 | 72 | +26 |

- **Where the large differences are:** at the top of the atmosphere.
  - At log g 2–3, 5–17% of models have max|ΔT| > 97 K. In 81–99% of those, |ΔT| at log τ = −5 is at least half the maximum.
  - 93–97% of them are at Teff ≤ 4000 K at log g 2–2.5 (59% at log g 3).
  - In the cool core, the p90 of |ΔT(log τ = −5)| is 163–336 K.
  - These are differences in the outermost, molecule-dominated layers. They contribute little to the spectrum: compare the Test B Arcturus RMS of 0.0009.
- **Deep offset:** GiantLayers is systematically warmer at log τ = +1, by +5 to +15 K in the cool core and +18 to +31 K in the extension. The p90 of |ΔT(+1)| is 13–46 K.
- **The "log g 2–3, max|ΔT| 97 K" watch item:**
  - I couldn't find where the 97 K figure was first recorded, so I can't say for certain which statistic it referred to.
  - The current numbers: at log g 2–3, median max|ΔT| is 47–51 K and the p90 is 72–216 K.
  - The excess is upper-atmosphere (log τ ≈ −5), at Teff ≤ 4000 K. It is not a deep-layer or convergence problem.
  - Whether that resolves the item: unknown until the item's definition is checked.
- Per node: `gl_minus_marcs_by_node.csv`. By log g: `gl_minus_marcs_notes.txt`.

## 6. Commits and files
- **Code:** main after PR 12 is 9cb2858. Grid model code commits are listed in section 0.
- **Emulators shipped in the package** (`src/giantlayers/data/`):
  - atmos_emulator.npz, the start-guess v2: commit a5f3e71, 615,424 bytes;
  - atmos_full_emulator.npz, full v0: commit 97aae37, 8.4 MB.
- **Training tools:** commit 44cd93f.
- **Last-2 attempts, f45122 and the whole 1 M☉ rerun (pilot, full rerun, mass continuation):** 44cd93f, from the Tempest checkout giantlayers_44c.
- **Grid folder:** `~/giantlayers-atmos/grid/` on Tempest (rebuilt 2026-12-15 from cool-core inventory v7), with inventory.txt (134,865 rows, mass column added) and summary.txt. The previous build is kept as `grid_v1a_v6b_20261213/`.
- **Files in this folder:**
  - node_convergence.csv: per (part, Teff, log g): points, converged, fraction, median and p90 iterations.
  - rescues_by_step.csv: the escalation ladder.
  - coolcore_provenance.csv: converged cool-core models by source campaign and commit.
  - emulator_by_node.csv: v2 and v1 median RMS ΔT and SynSpec flux RMS per held-out node.
  - gl_minus_marcs_by_node.csv: per node GL−MARCS statistics, with the count of MARCS models that have the deep jump.
  - gl_minus_marcs_notes.txt: by-log-g summary.
  - marcs_deep_jump_files.txt: MARCS files with a deep jump above 1000 K.
  - raised_mass_points.txt: the 85 cool-core points kept at a raised mass (Teff, log g, [M/H], [α/M], [C/M], mass).
