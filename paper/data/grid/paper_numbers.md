# GiantLayers grid, convergence and emulator numbers for the paper

Compiled 2026-12-13 from Tempest (`~/giantlayers-atmos`) and the Mac. Sources are the run summaries, `full_table.txt` files, status files,
inventories and emulator reports named below. "unknown" marks anything I could not verify from those files.
Convergence criterion throughout: max|ΔT| < 0.5 K between iterations (the `--tolerance` default). It was never relaxed to get a model through.

Status when this file was written:
- The last cool-core failure f45122 was still running (see 1.4).
- The 1 M☉ pilot for the 844 raised-mass models was still running (see 1.5).
- The cool-corner emulator v1 trials were still running.

These numbers will change when those runs finish.

## 0. Grid totals

| part | Teff (K) | log g | points | converged | not converged |
|---|---|---|---|---|---|
| cool core | 2800–4000 | −0.5–1.5 | 85,050 | 85,048 (+1 since, see 1.4) | 2 at build time |
| HGE extension | 3400–5500 | 0–3 (HGE band) | 49,815 | 49,815 | 0 |
| total | | | 134,865 | 134,863 at build time | 2 |

- Abundance axes for both parts: [M/H] −2.5…+1.0 (0.25 steps), [α/M] −1…+1 and [C/M] −1…+1 (0.25 steps).
- Duplicate parameter sets among converged models: 0.
- Masses:
  - HGE extension: all 1 M☉.
  - Cool core: 84,204 at 1 M☉, plus 844 that converged only at a raised mass (359 at 1.5, 185 at 2, 179 at 3, 121 at 5 M☉). See 1.5.
- Geometry: all spherical.
- Code commits by number of models:
  - cool core: e950a5f 60,092; 59566f9 11,007; 9cfe000 9,539; 7e484bf 2,552; e2eabf0 738; 5a725d5 563; 9aeea58 303; 368a61a 171; 9239e9f 74; 9f7ac73 9;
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
- **f45122:** still running when this file was written.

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
- **1 M☉ pilot** (30 models, weighted toward those that needed 3–5 M☉; ladder: v2 start, then 2a, 2b, 2c; code 44cd93f; 40 core-hour cap): running.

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
- **Diagnosis:** a MARCS artifact at its inner boundary. The GiantLayers model is smooth through those layers, and its layers above log τ = 1.8 agree with MARCS as usual. This was flagged earlier as "odd 2000 K points at 5000 K". The cause inside MARCS is unknown.
- **Effect on the statistics:**

  | part | statistic | all models | without jump models |
  |---|---|---|---|
  | extension | max\|ΔT\| median / p90 / p99 / max (K) | 48 / 102 / 339 / 2,143 | 48 / 99 / 331 / 958 |
  | cool core | max\|ΔT\| p99 (K) | 440 | 438 |

  RMS over log τ −4…0 is unaffected. These models are counted per node in `gl_minus_marcs_by_node.csv` (column n_marcs_deep_jump_gt1000K), and their file names are in `marcs_deep_jump_files.txt`.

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
- **Last-2 attempts and the 1 M☉ pilot:** 44cd93f, from the Tempest checkout giantlayers_44c.
- **Grid folder:** `~/giantlayers-atmos/grid/` on Tempest, with inventory.txt (134,865 rows) and summary.txt.
- **Files in this folder:**
  - node_convergence.csv: per (part, Teff, log g): points, converged, fraction, median and p90 iterations.
  - rescues_by_step.csv: the escalation ladder.
  - coolcore_provenance.csv: converged cool-core models by source campaign and commit.
  - emulator_by_node.csv: v2 and v1 median RMS ΔT and SynSpec flux RMS per held-out node.
  - gl_minus_marcs_by_node.csv: per node GL−MARCS statistics, with the count of MARCS models that have the deep jump.
  - gl_minus_marcs_notes.txt: by-log-g summary.
  - marcs_deep_jump_files.txt: MARCS files with a deep jump above 1000 K.
