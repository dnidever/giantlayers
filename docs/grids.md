# Model grids

GiantLayers grid v1 contains 134 865 spherical models of cool giants, all computed with `giantlayers-atmos`.
Every point converged to the standard criteria: a 0.5 K tolerance, flux errors under 0.5% and 2%, and a radiative-equilibrium residual of 10⁻² or less.

## Layout

The composition axes are the same as those of the APOGEE MARCS grid:

- [M/H] from −2.5 to +1.0;
- [α/M] from −1 to +1;
- [C/M] from −1 to +1.

All three are in 0.25 dex steps, which gives 1 215 mixtures per (T_eff, log g) node.
The microturbulence is 2 km/s.

| Part | T_eff | log g | Nodes | Models |
| --- | --- | --- | --- | --- |
| Cool core | 2800–4000 K in 100 K steps, plus 3750 K | −0.5 to 1.5 in steps of 0.5 | 70 | 85 050 |
| Extension | log g 2–2.5 (and 3 at 4000 K) for 3400–4000 K; 4250–5500 K in 250 K steps along the giant branch | 0 to 3 | 41 | 49 815 |

The models are written in MARCS `.mod` format on the standard 56-point log τ_R grid.
An inventory lists the code version, mass, iteration count and convergence diagnostics of each model.

## Mass

All models are at 1 M☉ except 85 cool-core points: 12 at 1.5 M☉, 9 at 2, 27 at 3 and 37 at 5 M☉.
All but one of these are at log g = −0.5, and most are at 3300–3800 K with [M/H] ≥ +0.5 and [C/M] ≥ +0.75.
For them no static 1 M☉ model was found even by mass continuation (see [Converging hard models](convergence.md)).
The mass is written in each model header and in the inventory.
Below log τ = 0, a higher mass changes the structure by only 7–21 K.
The outer layers are warmer than they would be at 1 M☉, by a median of 150–580 K at log τ −4.

## Comparison with MARCS

These statistics are for points where both codes converged, as the RMS temperature difference over log τ −4…0:

- **Cool core:** 59 079 points, median 14.5 K, 90th percentile 100 K. The tail is mostly carbon-enhanced models at 3200–3600 K.
- **Extension:** 48 042 points, median 11.2 K, 90th percentile 31.4 K.

GiantLayers is warmer at log τ = +1, by a mean of 5–15 K in the cool core and 18–31 K in the extension.
The largest differences are in the outermost, molecule-dominated layers.

## Deepest point of metal-rich, low-gravity models

In some metal-rich, low-gravity models of both grids, the deepest point (log τ = +2) is much hotter than the extrapolation of the layers above it:

- GiantLayers: 85 models have a last step above 1000 K and more than 2.5 times the previous step, and 265 do under a looser cut;
- MARCS: 93 models in the extension region and 19 in the cool core.

They are all at [M/H] ≥ +0.75, or at log g −0.5 near 4000 K.
Recomputing these models, from fresh starts and with the radiative-acceleration cap restricted to the outer layers, gives the same structure above log τ = 0.5 and still shows the step.
It reflects how the solution behaves at the inner boundary there, not the starting structure or the cap.
The affected models are listed in the release (`deep_step_models.txt`).
Treat their deepest one or two points with caution.

## Availability

Grid v1 was computed with the development versions that led to giantlayers 0.2.0; the inventory gives each model's commit.
Version 0.2.1 changes only the radiative-acceleration cap below log τ = 0. Recomputed with it, the 265 models most affected changed by a median of 0.1 K (at most 15 K) over log τ −5…0.5.
The grid and its README are available from the author, and a public archive with a DOI is planned.
