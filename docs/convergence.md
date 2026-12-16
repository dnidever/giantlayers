# Converging hard models

Most models converge with the default options of `giantlayers-atmos model`.
In the final grids, 99.85–99.9% of models converged on the first attempt, from an emulator start, in a median of 6 iterations.
The rest are cool, low-gravity, metal-rich or carbon-rich giants, where molecules make the opacity a steep function of temperature and radiation pressure nearly balances gravity in the outer layers.
This page lists the ways those models fail and the option that fixes each one.

None of these options loosens the convergence test.
Every model counts as converged only when all of these hold:

- the applied and the undamped temperature steps are below `--tolerance` (default 0.5 K) in every layer;
- the flux error below the RE/flux split is under 0.5%;
- the total flux error is under 2% at every depth with τ_R ≥ 10⁻³.

## What runs by default

| Mechanism | Option (default) | What it does |
| --- | --- | --- |
| Emulator start | `--start-grid auto` | Starts from the packaged neural-network emulator of T(τ)/T_eff. See [Emulators](emulators.md). |
| Opacity-aware step limit | `--kappa-limit 0.3` | Limits each layer's step to 0.3 / \|d ln κ_P / d ln T\|. This stops molecular dissociation runaways, for example C₃ in carbon-rich giants. |
| Global and per-layer limiter | `--limiter hybrid` | Scales the Newton step globally, but never below 0.3. Layers that still exceed a 5% change are clipped. |
| Oscillation damping | on (`--no-osc-damping` turns it off) | Damps layers whose correction changes sign. |
| Top-layer safeguard | on (`--re-safeguard`) | Uses the opacity-fixed derivative in RE rows where the opacity term cancels the Planck term. |
| χ-response Jacobian term | on at log g ≤ 1.5, τ_R < 10⁻² | Adds the response of J to the change of the optical-depth steps. This removes a 5–7 iteration limit cycle in the top layers. The term is dropped for the rest of a model's iterations if the undamped step stays above 1000 K for three iterations in a row. |
| Convective flux out of the RE rows above τ_R = 10⁻³ | on | Stops weak mixing-length blips from holding the outermost layers out of radiative equilibrium. `--re-tol` adds an RE-residual test. |
| g_rad cap | `--geff-min 0.5`, `--geff-min-deep 0.05` | Caps g_rad at 0.5 g above τ_R = 1 and at 0.95 g below. The cap changes from one value to the other linearly over 0.5 dex in τ_R, around `--geff-split-log-tau 0`. |
| log g continuation | `--continuation 2`, `--continuation-step 0.5` | Converges the model at log g + 0.5 (and + 1.0), then restarts the target from it. |
| Collapse retry | `--collapse-relax 0.1` | Retries a model whose spherical depth scale collapses, with the r(τ) update under-relaxed by 0.1 instead of 0.3. |
| g_rad cap retry | `--geff-retry 0.05` | Retries a spherical model that still fails once with the weaker 0.95 g cap at every depth. |

## Failure modes and fixes

| Symptom in the log | Cause | Fix |
| --- | --- | --- |
| Converges, but the upper layers are hundreds of K hotter than expected | The start sits on the hot one of two radiative-equilibrium branches in TiO- or H₂O-rich layers | A better start: the emulator (default), `--start model.mod`, or log g continuation |
| Temperature runaway in one layer, often near 2000 K in carbon-rich models | Dissociation of a molecule whose opacity falls as T⁻²⁵ or steeper | `--kappa-limit` (default) |
| Top ~14 layers cycle with a period of 5–7 iterations | The χ-response term is missing at higher gravity, or was dropped | Make sure it is on. Otherwise use `--anderson 4` |
| Corrections of a few to tens of K repeat every 6–9 iterations without decaying | A nearly periodic fixed-point orbit | `--anderson 4`. It is cheapest and most effective, so try it first. |
| Slow, stalling decrease near log τ ≈ −4.4 | An ill-conditioned step | `--newton-relax 0.5 --iterations 100` |
| "depth scale collapsed" | The r(τ) and P_g(τ) updates overshoot | `--radius-relax 0.1` (the collapse retry does this automatically) |
| g_rad/g above 1 in the outer layers, and the run collapses or stalls whatever you try | No static solution exists at this mass | The g_rad cap (default), or a higher `--mass`. See below. |

`--anderson N` keeps the last N iterates of the radiative layers and steps to the combination with the smallest correction (type-II Anderson mixing).
It switches on once the undamped step is below `--anderson-start-dT` (30 K), and `--anderson-beta` (default 1) sets its mixing.
In the extension grid it converged 55 of the 56 models that radius relaxation had not converged, in a median of 8 iterations and about 0.2 core-hours each.
That is about 15 times cheaper than radius relaxation.

## The escalation ladder used for the grids

Each grid point was tried with the defaults first. Points that failed went through these steps in order, stopping at the first that converged:

1. `--radius-relax 0.1 --iterations 60`
2. `--anderson 4 --iterations 60`
3. `--newton-relax 0.5 --iterations 100`

In hindsight, step 2 should come first.
For the few points left after these steps, continuation in another parameter worked:

- **From a converged neighbour:** `--start neighbour.mod --anderson 5`. This converged the 77 hardest MARCS-hole points.
- **In T_eff:** converge the same composition at T_eff + 50, + 25 and + 10 K, then start each step from the previous one with `--start`. This converged the last cool-core point, 3100 K, log g 1.0.
- **In mass:** converge the model at a higher mass, then lower the mass in small steps (5 → 4 → 3 → 2.5 → 2 → 1.75 → 1.5 → 1.25 → 1.1 → 1 M☉), starting each step from the previous one. Each step took about 20–30 iterations. This brought 759 of 844 raised-mass models back to 1 M☉.

`--skip-first-attempt` goes straight to log g continuation, which helps for retries of points already known to fail.
`--give-up-after N` stops a run once the undamped step has stayed above 100 K for N iterations (default 15 with continuation on).

## Models with no static solution

In metal- and carbon-rich giants at 3300–3800 K and log g = −0.5, radiation pressure on the molecular opacity of the outer layers reaches or exceeds gravity.
The g_rad cap makes those layers pseudo-static, a stand-in for the outflow that a static model cannot describe.
Where the cap binds, converged models change by at most 15 K at log τ −4 and 2 K deeper.
The run log prints g_rad/g at each iteration, and the `.mod` file records P_rad, so you can identify capped models.

If a model still fails, try a higher stellar mass.
At fixed log g, a larger mass means a larger radius, so the atmosphere is less extended relative to the star.
For log g = −0.5 and T_eff = 3500 K, a 1 M☉ star would have L ≈ 12 000 L☉, above the AGB tip for that mass.
Real stars there are more massive.

Grid v1 keeps 85 such points at 1.5–5 M☉.
The mass is written in each model header.

## Options that did not become defaults

These remain available, but the grids did not need them:

- `--accelerate`: Aitken extrapolation of slowly creeping layers.
- `--top-tau T --top-tol K`: a relaxed test above τ_R = T. This changes the convergence criterion, so the run reports "converged (layers above … within … K)".
- `--local-re-tau T`: a local radiative-equilibrium solve above τ_R = T.
- `--edd-relax F`: under-relaxation of the Eddington factors.
- `--formal-iterations N`: more formal solutions per iteration (default 2).
- `--grad-dilution`: hold g_rad/g fixed while the radii move.
- `--plane-parallel-fallback`: recompute a collapsing spherical model in plane-parallel geometry, and write it as such. This changes the physics, by 260–380 K at log τ −4 in this regime, so it is off by default (`--no-plane-parallel-fallback`).
- `--log-tau-top`: a shallower outer boundary. The model is written on its own grid.
