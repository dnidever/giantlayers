# MARCS-hole campaign: facts checked from the Tempest run files (2026-12-15)

Sources: Tempest `~/giantlayers-atmos/jobs/` (job scripts, `*_report.log`) and `runs/<stage>/*.status`.
Core-hours are wall time × allocated CPUs (8 per task in all of these stages), summed over the status files,
unless stated as Slurm accounting.

## 1. Tolerance and iteration limit of the earliest campaigns (Dec 1–9)

- No job script of these stages passes `--tolerance` (checked: full, pilot, pass1, pass2, rp, p2b, r3, the seed
  stages and every other `jobs/*.sbatch`). The `--tolerance` default was 0.5 K in every code version used
  (59566f9, 9239e9f, 5a725d5, 3720397, 9f7ac73, 368a61a, 7e484bf: `cli.py`, `default=0.5`).
  **So the earliest campaigns used the same 0.5 K criterion; the \todo in Section 2 can go.**
- Iteration limit: `--iterations 60` (40 for the few points run with the "reg" abundance files in full/pass2).
  The seed stage used 60 per attempt.

## 2. First full run (0.1.0) and the pilot reruns

| stage | dates | code | attempted | converged | core-hours |
|---|---|---|---|---|---|
| pilot of the full run (random 200 of the 24,956) | Dec 1 | 9239e9f | 200 | 169 | 250 |
| full run, first attempt (the other 24,756) | Dec 1 | 59566f9 | 24,756 | 19,875 | 15,179 |
| first retry, pass 2 (failures, `--skip-first-attempt`) | Dec 1–2 | 5a725d5 | 3,630 | 1,726 | 8,958 |
| pilot rerun 1 (rp: κ limit, continuation) | Dec 2–3 | 3720397 | 200 | 52 | 640 |
| pilot rerun 2 (p2b: + radius relaxation 0.1) | Dec 3–4 | 9f7ac73 | 200 | 115 (69 spherical, 46 plane-parallel) | 698 |

- **The 21,770 in the paper = 169 + 19,875 + 1,726**: the full run *including its first retry (pass 2)*.
  Attempted 24,956; core-hours of that row 250 + 15,179 + 8,958 = **24,387**. (Without pass 2: 20,044 converged,
  15,429 core-hours.) Slurm accounting for the full-run arrays alone agrees (15,179 from status files).
- **The 167 "pilot reruns"** = rp 52 + p2b 115. Both pilots ran **the same 200 failed points**, and no point
  converged in both, so: **attempted 200 points (400 runs), converged 167 points, 1,338 core-hours**.
  Note that 46 of the 167 were plane-parallel (fallback), not spherical.

## 3. Mass effect (the 759 points recomputed at 1 M☉)

File `mass_effect_759.txt` (per point: dT = T(1 M☉) − T(earlier mass) at log τ_R −5, −4, −2, 0, +1) and
`mass_effect_summary.txt`. The earlier masses of these 759: 1.5 M☉ 347, 2 M☉ 176, 3 M☉ 152, 5 M☉ 84
(the 85 still at higher mass are not included). Median |dT| / p90 |dT| (K):

| earlier mass | n | log τ −5 | −4 | −2 | 0 | +1 |
|---|---|---|---|---|---|---|
| 1.5 | 347 | 54 / 731 | 149 / 594 | 50 / 204 | 7.1 / 8.6 | 21 / 24 |
| 2 | 176 | 83 / 735 | 114 / 656 | 109 / 352 | 10.9 / 13.7 | 35 / 40 |
| 3 | 152 | 519 / 811 | 439 / 744 | 137 / 412 | 16.1 / 20.0 | 51 / 56 |
| 5 | 84 | 655 / 911 | 581 / 823 | 185 / 623 | 21.3 / 25.4 | 68 / 73 |
| all | 759 | 118 / 788 | 177 / 691 | 102 / 323 | 9.4 / 20.1 | 27 / 58 |

The 1 M☉ models are cooler in the outer layers in every group (median dT −54 to −655 K at log τ −5) and slightly
warmer at log τ +1. The difference grows with the mass change.

## 4. The hardest MARCS-hole points (neighbour start + Anderson)

From `runs/seed*/` and `runs/inventory/grid_inventory.txt`; check script output in `neighbour_seed_check.txt`.

- **The number is 77, not 87.** The neighbour-seed stage (Dec 9) took the 76 points that still had no spherical
  model (`jobs/seed_prep.py`: not converged, or plane-parallel only), plus 1 more later (seed4). seed2 converged
  65 of 76; the other 11 were rerun as seed3 (all 11 converged); seed4 1 of 1. **All 77 converged.**
- Every one converged from a converged neighbouring grid model (`--start`) with `--anderson 5` (Anderson over the
  last 5 iterates): true for all 77. Median 14 iterations, max 51.
- Not all at 1 M☉: 27 at 1 M☉, 12 at 1.5, 20 at 2, 10 at 3, 8 at 5 M☉ (the seed ladder tried the lowest mass
  first; many of these were later redone at 1 M☉ in the mass campaign).
- Where: 59 at log g −0.5 and 3000–3500 K; 16 at 2800–2900 K and log g −0.5 to 1.5; 2 at 3100/3200 K, log g 1.5.
- Cost: the stage table's 255 core-hours includes the 12-point seed pilot (status files: 31.8 wall-h × 8 =
  254; Slurm accounting 258 + seed4).
- **"17 of them"** is right: 17 of the 77 have both opposite neighbours along one axis converged at the same
  mass. The model minus the mean of those neighbours, **median over the 17**, is −3.5 to +1.1 K at log τ −5…+1,
  i.e. within 4 K at every depth (median |dev| 0.9–3.5 K). **Per model it is looser:** only 4 of the 17 are within
  4 K at every depth (−5…0); p90 |dev| 5–19 K, and one model is off by 74 K at log τ −2. Suggested wording: "the
  median deviation of the 17 from the mean of their neighbours is below 4 K at every depth (90th percentile 5–19 K)".
