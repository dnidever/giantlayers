# Opacity-sampling solver (`giantlayers.atmos`)

`giantlayers.atmos` is a MARCS-like model atmosphere code for cool giants. Models are 1D, LTE, and hydrostatic, in radiative plus convective (mixing-length) equilibrium, with spherical or plane-parallel geometry. It works on the standard 56-point MARCS Rosseland optical-depth grid and writes MARCS `.mod` files.

It is independent of the older knot-fitting solver (`giantlayers` command), and it is the one to use when the goal is to reproduce MARCS.

## Physics

| Part | Treatment |
| --- | --- |
| Chemistry | `lte_chemistry.Thermochemistry`: neutral and singly ionized atoms, H⁻ and 29 molecules (CO, H₂O, TiO, VO, CN, AlO, CrH, HCN, C₂H₂, C₃, …) |
| Continuum | The MARCS/Turbospectrum continuum package: the `jonabs` tables with the DETABS weighting (H, H⁻, He⁻, H₂⁺, metal bound-free and free-free), Borysow CIA (H₂–H₂, H₂–He, H₂–H, H–He), and Thomson plus Rayleigh scattering by H, H₂ and He. It agrees with Turbospectrum's `babsma` to about 1% through the photosphere. |
| Lines | Opacity sampling on a log-λ grid (R = 20 000, 1250 Å–20 µm, 101 505 points). Per-species cross-section tables σ(λ; T, P) are weighted with the chemical-equilibrium number densities, so any abundance mixture can be used without rebuilding tables. |
| Line profiles | Voigt (Humlíček W4). Damping is radiative, quadratic Stark ∝ T^{1/6}, and van der Waals (ABO when available, otherwise Unsöld-type ∝ T^{0.3}). Autoionizing lines (E_up above the ionization limit) are dropped; wings are cut at 2% of λ. |
| Hydrogen lines | Holtsmark (quasi-static linear Stark) wings with Griem's mean Stark coefficients, plus the Doppler core. |
| Transfer | Spherical Feautrier formal solution on tangent and core rays. Variable Eddington factors and Auer's sphericity factor are used in the moment equation, with exact coherent scattering. The material above the top layer has τ_λ = τ_R χ_λ/χ_R. |
| Hydrostatics | dP_g/dτ_R = (g(r) − g_rad)/κ_R, where g(r) = GM/r², r(τ_R = 1) = √(GM/g), and g_rad is computed from the flux-weighted extinction. |
| Convection | Henyey mixing length, with α = 1.5, ν = 8, y = 0.076 (as MARCS). |
| Temperature correction | A Newton step on radiative equilibrium Σκ(J − B) = 0 above τ_R = 1 and on r²(F_rad + F_conv) = const for 1 < τ_R < 3. Both are linearized through the inverse moment operator on the fixed τ_R grid. Below τ_R = 3, T and P are integrated inward together, with the gradient ∇ chosen so that the radiative (diffusion, calibrated to the transfer) plus convective flux equals the target. |

## Line tables

Build the tables once for a microturbulence; they are reused for every model and every mixture. For example, using the Synspec-format lists distributed with APOGEE/ASPCAP plus the full Kurucz diatomic lists:

```sh
giantlayers-atmos tables --output tables \
  --synspec gfATO.19.gz gfMOLsun.20.gz \
  --kurucz cnax.asc cnbx.asc coax.asc coxx.asc chax.asc chbx.asc chcx.asc ohnew.asc nh.asc \
           mgh.asc sihnew.asc sioxx.asc c2ax.asc c2ba.asc c2da.asc c2ea.asc \
  --kurucz-replaces \
  --exomol-xsec H2O=1H2-16O__POKAZATEL__R15000_0.3-50mu.xsec.TauREx.h5 \
                HCN=1H-12C-14N__Harris.R15000_0.3-50mu.xsec.TauREx.h5 \
                C2H2=12C2-1H2__aCeTY.R15000_0.3-50mu.xsec.TauREx.h5 \
                C3=12C3__AtLast.R15000_0.3-50mu.xsec.TauREx.h5 \
                TiO=48Ti-16O__Toto.R15000_0.3-50mu.xsec.TauREx.h5 \
  --exomol-lines ZrO=90Zr-16O__ZorrO.states.bz2,90Zr-16O__ZorrO.trans.bz2
```

`--exomol-lines` reads an ExoMol line list (`.states` and `.trans`, bz2 is fine), with g_l f = 1.4992 g_u A / ν². An optional third entry gives the nuclear-spin degeneracy to divide out. It replaces any other list for that species. `--only` limits a build to the named species.

**TiO:** use ExoMol's Toto list rather than the Synspec `gfTiO.20`. `gfTiO.20` has 2.1 million repeated entries (same wavelength, gf and lower level), which raise its total strength by about 1.45× at 3000 K. Overall it is 2–4× stronger than Toto from 5000 Å to 1.7 µm. On 46 cool models (≤3600 K), switching to Toto cut the median log τ −4…0 RMS against MARCS from 28 K to 19 K, and the offset at log τ −5 from +69 K to +14 K. MARCS uses the independent Plez (1998) TiO list. Adding ZrO (ZorrO, 47.7 million transitions; MARCS includes ZrO) changed the cool models little on average.

The `--exomol-xsec` files are ExoMol's precomputed cross-sections (www.exomol.com, "opacity" data type, TauREx format, R = 15 000 over 0.3–50 µm, 100–3400 K). They are interpolated onto the sampling grid at P = 10^2.5 dyn cm⁻²; outside 100–3400 K the nearest temperature is used. They are used where a line list is too large to handle directly (C₂H₂ and C₃ have 4–5 billion transitions) and for H₂O. The Synspec `H2O-8` list leaves out the weak lines, and on a 3200 K giant the full POKAZATEL list raises κ_Ross in the upper layers by about 15%.

The tables cover 1200–11 000 K (23 temperatures, equally spaced in θ = 5040/T).

The H₂O and TiO Synspec lists are in vacuum wavelengths; all others are converted from air. Kurucz log gf values are scaled by solar isotopic fractions. Expect about 1.7 GB of tables and roughly 15 minutes on four cores.

The Synspec molecular lists (`gfMOLsun`) contain only strong lines; CN has 88 000 lines, against 1.6 million in the Kurucz lists. Using the Kurucz lists for CN, CO, C₂, CH, OH, NH, MgH, SiH and SiO raised κ_Ross in the upper layers of a 4500 K giant by about 10%.

## Computing a model

```sh
giantlayers-atmos model --teff 4000 --logg 1.5 --mass 1 --tables tables \
  --metallicity -0.5 --alpha 0.2 --output s4000_g+1.5_m-0.5.mod
```

* `--mass 0` gives a plane-parallel model.
* `--abundances` takes a JSON mixture or a MARCS `.mod`, which reuses its abundances; the default is GS98.
* `--set C=8.2` overrides single elements.
* The default start is the packaged neural-network emulator (`--start-grid auto`; see [Emulators](emulators.md)).
    * `--start-grid none` uses the built-in line-blanketed T(τ)/T_eff templates. These are the 3000, 3500 and 4500 K templates blended by T_eff, plus a carbon-star template when C/O > 1.
    * `--start model.mod` uses another model, scaled to the new T_eff.
* With eight threads, an iteration takes about 12 s at full resolution. Models converge in a median of 6 iterations from the emulator start, or 9 from the template.
* `--tolerance` (default 0.5 K) and `--iterations` (default 40) set the convergence tolerance and the iteration limit. For hard models, see [Converging hard models](convergence.md).
* Other model options:
    * `--resolution` (default 20 000): the sampling resolving power.
    * `--mlt-alpha` (default 1.5): the mixing length.
    * `--deep-step` (default 0.05): the log τ spacing below log τ = 0.5 during the iteration.
    * `--native-grid`: write the computation grid instead of resampling onto the MARCS grid.
    * `--scale-species SPECIES=FACTOR`: a diagnostic that scales one species' line opacity.
* `giantlayers-atmos startgrid MODELS... --output index.npz` builds an interpolation index for `--start-grid`. `--exclude FILE` skips the files named in FILE.

From Python:

```python
from giantlayers.lte_chemistry import Thermochemistry
from giantlayers.atmos.opacity import Opacity
from giantlayers.atmos.model import Atmosphere, Settings, _default_grid
from giantlayers.atmos.cli import template_temperature
from giantlayers.atmos.export import write_marcs

chem = Thermochemistry()
op = Opacity("tables", abundances, chem)
lt = _default_grid()
atm = Atmosphere(Settings(teff=4000, logg=1.5, mass=1.0), op, abundances,
                 log_tau=lt, temperature=template_temperature(lt, 4000), chemistry=chem)
atm.iterate(30)
write_marcs(atm, "model.mod")
```

## Running many models: speed and GPUs

A 3600 K, log g 1.0 spherical model takes about 110 s on 4 CPU cores.
Grid models are independent of each other. On a CPU node, more models finish
per hour when several run side by side with one or two threads each than when
one model at a time uses every core. On 4 cores, four one-thread runs side by
side gave 1.35 times the throughput of four-thread runs one after another, with
identical models. Set the thread count with `NUMBA_NUM_THREADS`.

`--jacobian-reuse-dT 10` keeps the radiative Jacobian once the undamped
temperature step is below 10 K (for at most `--jacobian-reuse-max`, default 3,
iterations in a row). The residuals are recomputed every iteration, so the
model converges to the same solution, within the convergence tolerance. Each
reused iteration skips the second opacity evaluation and the linearization,
about a third of its time. It is off by default.

`--table-cache DIR` (or `$GIANTLAYERS_TABLE_CACHE`) writes a prepared copy of
the line tables on the first run. Later runs memory-map it, so loading the
tables takes about 0.01 s instead of about 9 s. Runs on the same node then
share one copy of the 1.4 GB of tables instead of each holding its own. The
cache is rebuilt automatically when the table files change.

On an NVIDIA A40, `--gpu` runs a 3600 K, log g 1 model at 3.8 s per iteration (2.8 s after the first), against 11.5 s (7.8 s) with eight CPU threads. That is 3.0 times faster per iteration and 2.4 times in wall time, with identical temperatures.

`--gpu` computes the line and continuum opacity sums, the radiative
transfer and its linearization (the radiative part of the Jacobian) on an
NVIDIA GPU. It needs numba's CUDA target
(`pip install "numba-cuda[cu12]"`). The kernels do the same arithmetic as the
CPU code, so models agree with CPU runs to roundoff. The chemistry,
convection and hydrostatic bookkeeping stay on the CPU. Check the kernels on a
GPU node with `python -m pytest tests/test_atmos_gpu.py`; without a GPU, these
tests run in numba's CUDA simulator when `NUMBA_ENABLE_CUDASIM=1` is set.

## Comparison with MARCS

These are spherical, 1 M_⊙, solar models with 2 km/s microturbulence, using the MARCS abundances and the MARCS τ_R grid. The iteration started from the MARCS temperatures and was run to convergence (max |ΔT| < 0.5 K). Flux is constant to 0.2%, and radiative equilibrium holds to better than 10⁻⁴.

| T_eff / log g | top layer ΔT | log τ −4…0: mean / RMS / max ΔT | log τ 0…2: RMS / max ΔT | Δlog P_g (−4…0) |
| --- | --- | --- | --- | --- |
| 3500 / 1.0 | +19 K | +32 / 33 / 39 K | 27 / 61 K | +0.040 |
| 4000 / 1.5 | +6 K | +12 / 15 / 30 K | 24 / 54 K | +0.008 |
| 4500 / 2.0 | −31 K | +8 / 12 / 22 K | 25 / 38 K | +0.011 |
| 5000 / 2.0 | −29 K | +13 / 20 / 37 K | 31 / 42 K | +0.015 |

The iteration uses the MARCS grid above log τ = 0.5 and 0.05 dex steps below it, and the result is resampled onto the MARCS grid for output. On the plain MARCS grid the steep, inefficient top of the convection zone is under-resolved, and 3500/1.0 then comes out up to 380 K hotter than MARCS at log τ 1.2. With MARCS's own structure, the Henyey convection reproduces the MARCS convective velocities to about 5%.

### Other metallicities

These MARCS models are scaled-solar ([α/M] = 0). The iteration starts from the built-in solar template, not from the MARCS temperatures.

| Model | [M/H] | log τ −4…0: RMS / max ΔT | log τ 0…2: RMS / max ΔT | Δlog P_g (−4…0) |
| --- | --- | --- | --- | --- |
| 4500 / 2.0 | −2.0 | 8 / 15 K | 40 / 47 K | +0.001 |
| 4500 / 2.0 | −1.0 | 8 / 13 K | 39 / 47 K | +0.006 |
| 4500 / 2.0 | +0.5 | 16 / 31 K | 18 / 34 K | +0.013 |
| 4000 / 1.5 | −2.0 | 16 / 54 K | 33 / 40 K | +0.011 |
| 4000 / 1.5 | −1.0 | 15 / 45 K | 33 / 46 K | +0.013 |
| 4000 / 1.5 | +0.5 | 17 / 28 K | 15 / 32 K | +0.007 |


### Alpha-enhanced and carbon-varied mixtures

Reference models are from the APOGEE MARCS v3 grid (2016, SDSS DR17). In that grid oxygen follows the alpha elements. Each run takes its abundances from the MARCS `.mod` file and starts from the built-in template.

| Model | [M/H] | [α/M] | [C/M] | log τ −4…0: RMS / max ΔT | log τ 0…2: RMS / max ΔT |
| --- | --- | --- | --- | --- | --- |
| 4500 / 2.0 | 0 | 0 | 0 | 12 / 22 K | 25 / 38 K |
| 4500 / 2.0 | 0 | +0.50 | 0 | 16 / 32 K | 23 / 40 K |
| 4500 / 2.0 | 0 | −0.25 | 0 | 9 / 16 K | 27 / 38 K |
| 4500 / 2.0 | 0 | 0 | +0.25 | 9 / 15 K | 25 / 37 K |
| 4500 / 2.0 | 0 | 0 | +0.50 | 11 / 18 K | 25 / 38 K |
| 4500 / 2.0 | 0 | 0 | −0.50 | 15 / 28 K | 25 / 38 K |
| 4500 / 2.0 | −1 | +0.25 | 0 | 8 / 14 K | 38 / 45 K |
| 4500 / 2.0 | −1 | +0.50 | 0 | 8 / 15 K | 36 / 45 K |
| 4000 / 1.5 | 0 | 0 | 0 | 15 / 30 K | 24 / 54 K |
| 4000 / 1.5 | 0 | +0.50 | 0 | 19 / 31 K | 21 / 44 K |
| 4000 / 1.5 | 0 | −0.25 | 0 | 8 / 17 K | 24 / 53 K |
| 4000 / 1.5 | 0 | 0 | +0.25 | 10 / 22 K | 23 / 52 K |
| 4000 / 1.5 | 0 | 0 | +0.50 | 6 / 18 K | 23 / 52 K |
| 4000 / 1.5 | 0 | 0 | −0.50 | 17 / 30 K | 25 / 55 K |
| 4000 / 1.5 | −1 | +0.25 | 0 | 17 / 46 K | 32 / 48 K |
| 4000 / 1.5 | −1 | +0.50 | 0 | 17 / 42 K | 31 / 52 K |
| 3500 / 1.0 | 0 | 0 | 0 | 33 / 39 K | 27 / 61 K |
| 3500 / 1.0 | 0 | +0.50 | 0 | 45 / 57 K | 22 / 48 K |
| 3500 / 1.0 | 0 | −0.25 | 0 | 11 / 19 K | 27 / 61 K |
| 3500 / 1.0 | 0 | 0 | +0.25 | 17 / 31 K | 24 / 57 K |
| 3500 / 1.0 | 0 | 0 | −0.50 | 40 / 48 K | 28 / 64 K |
| 3500 / 1.0 | 0 | 0 | +0.50 | 144 / 362 K (carbon star; see below) | 20 / 50 K |

Notes:

* At 4000 / 1.5 with [C/M] = +0.5 the outermost layer is 69 K hotter than MARCS; the rest of the atmosphere agrees.
* The 3500 / 1.0, [C/M] = +0.5 model is a carbon star; see below.
* The TiO-rich upper layers of cool models can have two radiative-equilibrium solutions, a hot one and a cool one. That is why the start blends 3500 K and 4500 K templates by T_eff. With the 4500 K template alone, 3500 / 1.0 at [α/M] = +0.5 settled on the hot solution and was 185 K RMS off MARCS.

### Cooler giants

APOGEE MARCS v3 reference models, solar mixture, with the ExoMol POKAZATEL H₂O tables and a start from the built-in template:

| Model | log τ −4…0: RMS / max ΔT | log τ 0…2: RMS / max ΔT | Δlog P_g (−4…0) | Iterations |
| --- | --- | --- | --- | --- |
| 3200 / 1.0 | 26 / 38 K | 30 / 63 K | +0.036 | 13 |
| 3000 / 0.5 | 21 / 35 K | 27 / 64 K | −0.008 | 5 |
| 2800 / 0.5 | 15 / 32 K | 29 / 62 K | −0.004 | 5 |
| 4000 / 1.5 (regression check) | 15 / 30 K | 24 / 54 K | +0.008 | 8 |

With the truncated Synspec H₂O list, 3200 / 1.0 was 49 K RMS off, with P_g 0.085 dex high. Below about 3200 K, the upper layers have a hot and a cool radiative-equilibrium solution, as for the TiO-rich 3500 K model above. A start from the 3500 K template landed 3000 / 0.5 on the hot one (700 K too hot), and the 3000 K template fixes that.

### Carbon star

The 3500 / 1.0, [C/M] = +0.5 model (C/O = 1.7) converges in 7 iterations from the carbon-star template. It is still 144 K RMS (max 362 K) off MARCS over log τ −4…0, and it is 261 K too hot at log τ −5 (release 0.2.1). On the MARCS structure our κ_Ross is 1.3–3 times MARCS's in the upper layers, mostly from C₂, C₂H₂ and C₃. So the carbon-molecule data (ExoMol versus the Jørgensen lists MARCS uses) and probably the polyatomic chemistry differ. Carbon-star models should be treated as approximate.

## Validation on 100 APOGEE MARCS models

The models span T_eff 2800–5500 K, log g 0–3 and [M/H] +0.5 to −2.5, with alpha and carbon variants.
They were run with giantlayers 0.2.1 (tag `paper-v0.2`) at full resolution and 8 threads, from the built-in template (`--start-grid none`), with the default options: tolerance 0.5 K and up to 40 iterations.
Eight of the points (all at log g 0 with scaled-solar mixtures) are holes in the APOGEE MARCS grid, filled there with a neighbour of different composition.
They count for convergence but are left out of the comparison, which therefore uses 92 models.
Differences are GL − MARCS at the MARCS depth points.

- **Converged:** 100 of 100, in a median of 9 iterations (range 6–33). An iteration takes a median of 12 s, and a model under 3 minutes.
- **Flux:** at convergence, the flux error below the split has a median of 0.09% (max 0.5%). The total flux is constant to 0.75% at every depth with τ ≥ 10⁻³.

| Group (log τ −4…0) | n | Median RMS | Max RMS | Median Δlog Pg | Median ΔT at log τ −5 |
|---|---|---|---|---|---|
| All | 92 | 12.9 K | 51.7 K | +0.009 | −16 K |
| 2800–3300 K | 36 | 20.3 K | 51.7 K | +0.022 | +24 K |
| 3600–4000 K | 21 | 8.2 K | 23.9 K | +0.008 | −16 K |
| 4500–5000 K | 24 | 9.2 K | 21.7 K | +0.007 | −22 K |
| 5500 K | 11 | 10.0 K | 28.5 K | +0.000 | −43 K |

Over log τ 0…2 the median RMS is 28 K, which comes from the onset of convection.
In the two 5500 K, log g 0 models, MARCS jumps from about 9300 to 13 900 K between log τ 1.8 and 2.0, while GiantLayers stays smooth.
The per-model data and plots are in `paper/data/paper-data-v0.2.1` and `paper/figures`.
Earlier versions are in `paper/data/paper-data` (`paper-v0.1`) and `paper-data-v0.2`.

### Solver options

- **Convection in the RE rows (default):** the radiative-equilibrium rows include the convective flux divergence, Σ w κ (J − B) = (1/ρ) dH_conv/dr, and convection moves the RE/flux split up only where it carries more than 2% of the flux (`--switch-fconv 0.02`, never above τ = 10⁻³). Before this, a weak convective layer near τ ≈ 0.01 in metal-poor and carbon-rich cool giants pulled the split up and stalled the iteration. On the 52 models that still failed this converges 32, with the total flux within 0.7% at every depth; all 100 validation models converge, at a cost of +0.6 K in the median RMS against MARCS (largest change 59 K in log τ −4…0). `--no-re-convective --switch-fconv 0.001` restores the old behaviour. Convective flux at interfaces above τ = 10⁻³ (`--switch-min-tau`) is left out of these rows: there MLT gives tiny, intermittent fluxes (10⁻⁵–10⁻³ of the total) whose divergence, divided by the low density, outweighed the radiative terms by 3–4 orders of magnitude and held the top layers 20–37% out of radiative equilibrium (and up to a few hundred K too warm at log τ ≈ −5) while the model still passed the step-size test. `--re-tol` optionally adds the RE residual to the convergence test.
- **Convergence test:** max |ΔT| and the undamped step below the tolerance, the flux error below the split under 0.5%, and the total (radiative plus convective) flux error under 2% at every depth with τ ≥ 10⁻³. MLT blips in the outermost layers are ignored, as in the split.
- **Starting structure:** the default `--start-grid auto` uses the packaged start-guess emulator; `--start-grid INDEX` starts from the inverse-distance-weighted mean T(τ) of the 6 nearest converged models in (T_eff, log g, [M/H], [α/M], [C/M]) of an index, such as the packaged `atmos_startgrid.npz` (21 988 of our converged models: every converged point of the 24 956 low-gravity APOGEE MARCS failures at T_eff ≤ 4000 K, log g ≤ 1.5, plus earlier models out to 8000 K and log g 5.5); `none` forces the template. See [Emulators](emulators.md). Continuation still applies if the start fails.
- **Continuation:** if a model fails or stalls from the template, `giantlayers-atmos model` converges the same model at log g + 0.5 (`--continuation`, default 2 levels) and restarts from it. In cool, very low-gravity models the template is too hot in the upper layers, and the iteration can stall around a spurious warm bump. Restarting from a converged neighbour removed most of these stalls, and different starts converged to the same structure within 5 K.
- **Optical-depth response in the Jacobian (default at log g ≤ 1.5):** heating a layer raises its χ_λ/χ_R, which shifts the optical-depth scale and J in the layers above and below it. Without this term the RE Jacobian under-predicted the upward coupling 3–6× in cool molecular top layers, the Newton step overshot, and the top ~14 layers fell into an exact limit cycle (period 5–7). With the term (for τ_R < 10⁻², `--chi-jacobian-tau`) the Jacobian matches finite differences to ~5%, and 11 of 11 models that had cycled converge spherically in 13–33 iterations. At all depths it made spherical models near-singular around log τ −1, so it is limited to the outer layers; if the undamped step still stays above 1000 K for iterations 1–3 (one warm metal-poor validation model, where the term nearly cancels along one direction), it is dropped for that attempt. It changes the 100 validation models by ≤ 0.3 K (one 7.9 K at log τ −5), but doubles the iterations of three cool metal-poor dwarfs, hence the log g limit. `--no-chi-jacobian` turns it off.
- **Collapse retry (default):** a spherical model whose depth scale collapses is first retried with stronger under-relaxation of the r(τ) updates (`--collapse-relax 0.1`, against the normal `--radius-relax 0.3`). The collapses are mostly the depth-scale update overshooting in extended models: 0.1 converged 2 of 3 test collapses spherically, and changed the 100 validation models by at most 1.9 K, but costs about 2 extra iterations and slows some log g −0.5 models, so it is used only after a collapse.
- **Plane-parallel fallback (opt-in, `--plane-parallel-fallback`):** at log g ≤ 0, a spherical model whose depth scale still collapses is recomputed plane-parallel and written as such (mass 0, `p` geometry), so it is easy to pick out. In metal- and carbon-rich cool giants at log g −0.5 the spherical iteration lets the outer layers extend and lose support, even started from a converged structure, while the plane-parallel problem converged in all 7 cases tested (final g_rad/g 0.2–0.8). It is off by default, because plane-parallel and spherical models differ by up to a few hundred K in the upper layers and should not be mixed in one grid without the user choosing it.
- **Radiative-acceleration cap (default):** in hydrostatic equilibrium g_rad is capped at 0.5 g in the outer layers (`--geff-min 0.5`; before 0.2.0's change, 0.95 g) and at 0.95 g below log τ_R = 0 (`--geff-min-deep 0.05`, `--geff-split-log-tau 0`, linear over 0.5 in log τ). In 0.2.0 the 0.5 g cap applied at every depth; in about 85 metal-rich, low-gravity models it bound in the radiation-dominated deepest layers and made T jump at log τ 1.8–2.0 (by up to ~4000 K, similar to MARCS there), while leaving log τ ≤ 0.5 unchanged. `--geff-min-deep 0.5` restores the 0.2.0 behaviour. In the coolest metal- and carbon-rich giants at log g ≤ 0 the outer layers (log τ ≈ −5…−2.5) reach g_rad/g of 1–4, so no static atmosphere exists and the depth scale collapsed or the iteration stalled. With the cap, 9 of 15 points that failed with every other option (shallower top, 10–15 M☉, Anderson mixing) converge, and they sit within 30–40 K of same-mass neighbours at every depth. Models whose g_rad stays below 0.5 g are unchanged; where the cap binds, converged models change by ≤ 15 K at log τ −4 and ≤ 2 K deeper. The outer layers of capped models are pseudo-static, standing in for a wind. **Cap retry (default):** a spherical model that still fails under the cap (after continuation) is rerun once with the 0.95 g cap at every depth (`--geff-retry 0.05`; `--geff-retry 0` turns it off). In the validation set this was needed only at 0.2.0, where one α-rich 5500 K, log g 0 model stalled under the 0.5 g cap and converged on the retry to within 0.1 K of its 0.95 g solution. Other opt-in options for hard cases: `--anderson N` (Anderson mixing of the Newton iterates) and `--log-tau-top` (shallower outer boundary).
- **Radiation pressure:** g_rad/g is printed every iteration. g_rad > g in an intermediate structure does not by itself mean there is no solution. A collapsed depth scale (zero-thickness layers, or a hydrostatic extension beyond 3 stellar radii) stops the run with an error.

- Warm low-gravity models (T_eff > 4500 K, log g < 1) blend in a 5000 K, log g 0 starting template. Their outer layers are cooler relative to T_eff, and from the 4500 K, log g 2 template, 5000/0.0 settled about 900 K too hot there. The convection-zone integration also damps layers whose change flips sign.
- The chemistry is extrapolated to 20 000 K (`Thermochemistry(extend_to=...)`): partition functions as power laws, molecular log K_p linearly in 1/T, with no second ions. In the 5500/0.0 references, T jumps from 9340 K at log τ 1.8 to 13 920 K at log τ 2 while P_g falls inward. Gas plus radiation pressure stays smooth there, so the point is consistent with hydrostatic equilibrium, and our shallower gradient in that layer is a real, still-open difference. Down to log τ 1.4 we agree to about 70 K.
- Speed: one full-resolution iteration takes about 12 s with eight threads (about 30 s on four cores in early versions). The 52 continuum components are summed in a single Numba kernel, and the chemistry warm-starts from the previous solution at the same temperature.

- `--limiter hybrid` (default): the Newton step is scaled globally, but never below 0.3. Layers that still exceed the 5% limit are clipped one by one. `global` was the old behaviour.
- `--kappa-limit C` (default 0.3; 0 turns it off): each layer's step is also kept below C / |d ln κ_P / d ln T|, where κ_P is the Planck-weighted absorption. In carbon-rich cool giants C3 carries 20–45% of the absorption near τ = 0.01, and its opacity falls as T^−25 to T^−70 above about 2050 K as it dissociates. A layer that overshoots past 2000 K loses its C3 and runs away to a hot shelf near 3500 K; this limiter keeps the Newton step in the linear regime there. H2O (and OH, TiO) dissociation near 1800-2400 K does the same in metal-rich carbon-normal models. It converged 6 of 8 carbon-rich stalls that failed before (0 of 8 without it); on the 100 validation models it changes T by at most 1 K, with the same RMS against MARCS and about 30% less wall time.
- **Top-layer safeguard (default):** in the outermost layers (log τ −5 to −3.4) the opacity term Σ w (∂κ/∂T)(J − B) of the RE Jacobian can cancel the Planck term when H2O, C2H2 or Fe opacity falls steeply with T, giving Newton steps of 10³–10⁴ K that flip sign every iteration. Where it cancels or flips the diagonal, that row uses the opacity-fixed derivative (`--no-re-safeguard` turns this off), and `--kappa-limit` only acts at τ ≥ 10⁻⁴ (`--kappa-limit-min-tau`). It converged 2 of 4 top-layer stalls (0 before), never triggered in the carbon-rich C3 models, and changed the 100 validation models by at most 0.3 K.
- `--deep-start convective --fconv-threshold 0.3` (default): the inward integration of the convection zone starts where convection carries 30% of the flux. `tau` starts it at τ = 3.
- Spherical hydrostatics first converge the plane-parallel structure, then under-relax r(τ).
- The switch between RE and flux equations only moves upward.
- Layers whose correction changes sign are damped individually.

## Models MARCS did not converge

This was an early test, made with development code before 0.1.0 and a 2 K tolerance. For the final calculation of every missing point and the complete GiantLayers grids, see [Model grids](grids.md) and [Converging hard models](convergence.md).

The APOGEE MARCS grid has 90 149 failed points out of 473 850. A random sample of 500 of them, plus 60 models just beyond the grid edges, was computed with the default options.

| Starting structure | Sample of 500 | Extension (60) |
|---|---|---|
| Template only | 309 | 43 |
| + log g continuation and neighbour starts | 377 | 60 |
| + interpolated start | 418 | 60 |
| + two bootstrap rounds (converged models added to the index) | 429 | 60 |

Counts accumulate over routes. "Converged" means the applied and undamped steps are below 2 K and the flux error below 0.5%.

- From the interpolated start, all 100 control models (50 of them removed from the index) converged in a median 6–8 iterations instead of 12. They match the template-started solutions to within 5.3 K at every depth.
- No control converged from the template and failed from the interpolated start.
- Whether a model converges does not depend on its distance to the nearest indexed model.
- Bootstrapping helps little after the first pass (10 more, 7 of them hot), so the remaining failures are not a starting-guess problem.
- An index of our own 577 converged models works as well as one that adds 8 676 MARCS models (hold-out controls: 50 of 50 against 49 of 50, both a median of 8 iterations).
- Of the 52 that do not converge, 42 stall in the upper layers (τ < 0.1), mostly metal-poor ([M/H] < −1.5) or carbon-rich models at 2800–3600 K, where molecules there respond sharply to T. g_rad/g is below 1 in 44 of them.
- The remaining failures are mostly at T_eff < 3700 K and log g ≤ 0, plus hot (T_eff ≥ 7250 K, log g −0.5) models whose depth scale collapses under radiation pressure.

## Known differences from MARCS

* **Opacity.** κ_Ross at the MARCS structure is 4–8% below MARCS, but within ±5% of Kurucz's ATLAS9 Rosseland tables (−3% at 5000 K, −5% at 7000 K).
  * Sampling is converged to below 1%, and the wing cut and line floor change κ by less than 0.1%, so the difference is in the line data.
  * Raising all line opacity by 15% changes T(τ_R) by only 1–2 K and P_g by about 3%.
* **Carbon stars.** These converge, but are about 150 K off MARCS in the upper layers; see above.
* **Hydrogen lines.** These use a quasi-static approximation. MARCS uses HLINOP-type profiles.

## Command-line reference

Generated from the argument parser of release 0.2.1 (`giantlayers-atmos SUBCOMMAND --help` prints the same).

### `giantlayers-atmos model`

| Option | Default | Meaning |
| --- | --- | --- |
| `--abundances` |  | JSON {element: log eps} or a MARCS .mod (default GS98) |
| `--metallicity` | `0.0` | [M/H] scaling |
| `--alpha` | `0.0` | [alpha/M] enhancement |
| `--set` |  | override, e.g. C=8.2 |
| `--vmic` | `2.0` | microturbulence (km/s) |
| `--teff` | required | effective temperature (K) |
| `--logg` | required | log g (cgs) |
| `--mass` | `1.0` | M_sun; 0 for plane-parallel |
| `--mlt-alpha` | `1.5` | mixing-length parameter α |
| `--tables` | required | directory of line tables |
| `--start` |  | MARCS .mod whose T(τ) (scaled by Teff) starts the iteration |
| `--iterations` | `40` | maximum iterations per attempt |
| `--tolerance` | `0.5` | stop when max \|ΔT\| < this (K) |
| `--deep-step` | `0.05` | log τ spacing below log τ = 0.5 during the iteration (0: MARCS grid) |
| `--native-grid` | flag | write the computation grid instead of resampling onto the MARCS grid |
| `--limiter` | `hybrid` | step limiter for the Newton correction; one of `global`, `layer`, `hybrid` |
| `--deep-start` | `convective` | where the inward integration of the convection zone starts; one of `tau`, `convective` |
| `--fconv-threshold` | `0.3` | convective flux fraction that starts it (with --deep-start convective) |
| `--switch-fconv` | `0.02` | convective flux fraction above which flux equations replace RE |
| `--geff-min` | `0.5` | keep the effective gravity g - g_rad at least this fraction of g in hydrostatic equilibrium in the outer layers, i.e. cap g_rad at (1 - GEFF_MIN) g above log tau_R = GEFF_SPLIT_LOG_TAU (default 0.5; 0.05 = the 0.95 g cap) |
| `--geff-min-deep` | `0.05` | the same floor below log tau_R = GEFF_SPLIT_LOG_TAU (default 0.05, a 0.95 g cap; set it equal to --geff-min for one cap at every depth, as in 0.2.0) |
| `--geff-split-log-tau` | `0.0` | log tau_R where the floor changes from --geff-min to --geff-min-deep (linear over 0.5 in log tau; default 0) |
| `--geff-retry` | `0.05` | if a spherical model fails with --geff-min, retry it once with this weaker g_rad cap at every depth (0 = off; default 0.05, the 0.95 g cap) |
| `--log-tau-top` | `-5.0` | outer boundary in log tau_Ross (default -5, the MARCS grid); a shallower top drops the outer grid points and writes the model on its own grid |
| `--anderson` | `0` | Anderson mixing depth for the radiative-layer Newton iteration, for models stuck in a limit cycle (0 = off; try 3-5) |
| `--anderson-start-dT` | `30.0` | switch Anderson mixing on once the undamped step is below this (K) |
| `--anderson-beta` | `1.0` | Anderson mixing parameter (default 1) |
| `--jacobian-reuse-dT` | `0.0` | keep the radiative Jacobian of the last full linearization once the undamped step is below this (K); the residuals stay fresh, so the converged model is the same, and each reused iteration skips the second opacity evaluation and the linearization (0 = off; try 5) |
| `--jacobian-reuse-max` | `3` | rebuild the Jacobian after at most this many reused iterations in a row |
| `--re-tol` | `0.0` | also require max \|RE residual\| in the RE rows below this to converge (default 0 = off) |
| `--no-re-convective` | flag | leave the convective flux divergence out of the radiative-equilibrium rows |
| `--kappa-limit` | `0.3` | opacity-sensitivity step limiter: per layer \|dlnT\| <= KAPPA_LIMIT / \|d ln kappa_P / d ln T\| (default 0.3; 0 = off) |
| `--kappa-limit-min-tau` | `0.0001` | apply --kappa-limit only at Rosseland tau >= this (default 1e-4) |
| `--plane-parallel-fallback` | flag | recompute a spherical model at log g <= 0 whose depth scale collapses as plane-parallel (written as plane-parallel, mass 0); off by default so a grid never mixes geometries silently |
| `--no-plane-parallel-fallback` | flag | (default) no plane-parallel fallback |
| `--no-chi-jacobian` | flag | leave out the response of J to the optical-depth steps in the Newton Jacobian (by default it is included for tau_R < --chi-jacobian-tau at log g <= 1.5) |
| `--chi-jacobian` | flag | include the χ-response term (the default at log g ≤ 1.5) |
| `--chi-jacobian-tau` | `0.01` | include the chi-response term only for layers with tau_R below this (default 1e-2; 0 = all) |
| `--newton-relax` | `1.0` | factor applied to every Newton temperature correction (default 1) |
| `--no-osc-damping` | flag | turn off the per-layer damping of sign-flipping Newton corrections |
| `--edd-relax` | `1.0` | under-relaxation of the Eddington factors and surface factor between iterations (1 = none) |
| `--formal-iterations` | `2` | formal-solution iterations per radiation step (default 2) |
| `--local-re-tau` | `0.0` | above this Rosseland tau, solve each layer's radiative equilibrium locally with J and Pg fixed and the full kappa(T), instead of the coupled Newton step (0 = off; try 1e-3) |
| `--accelerate` | flag | Aitken extrapolation of layers whose corrections shrink geometrically (for slowly creeping top layers) |
| `--top-tau` | `0.0` | relaxed convergence test above this Rosseland tau (0 = off): those layers need \|dT\| < --top-tol only |
| `--top-tol` | `20.0` | temperature tolerance (K) for layers above --top-tau (default 20) |
| `--collapse-relax` | `0.1` | if a spherical model's depth scale collapses, retry it with this --radius-relax before any plane-parallel fallback (0 = off; default 0.1) |
| `--radius-relax` | `0.3` | under-relaxation factor of the spherical depth-scale updates (default 0.3) |
| `--grad-dilution` | flag | spherical hydrostatics hold g_rad/g fixed (g_rad scaled as 1/r^2) while the radii move between transfer solutions |
| `--no-re-safeguard` | flag | keep the full opacity term in the radiative-equilibrium rows (by default it is dropped from a row's diagonal where it cancels or flips the Planck term) |
| `--re-safeguard` | flag | drop the opacity term from a radiative-equilibrium row's diagonal where it cancels or flips the Planck term (stops top-layer Newton oscillations) |
| `--switch-min-tau` | `0.001` | flux equations are never used above this Rosseland τ |
| `--gpu` | flag | compute the line/continuum opacities and the radiative transfer on a CUDA GPU (needs numba-cuda); results agree with the CPU to roundoff |
| `--table-cache` |  | directory for a prepared copy of the line tables: built on first use, then memory-mapped (fast start, pages shared by runs on one node); default $GIANTLAYERS_TABLE_CACHE, else none |
| `--start-grid` | `auto` | index (.npz from `startgrid`) of converged models whose interpolated T(τ) starts the iteration, or an emulator file from tools/train_emulator.py; 'auto' (default) uses the packaged emulator, else the packaged index, if there is one; 'none' starts from the template |
| `--continuation` | `2` | if a model fails, converge it at log g + step first (up to this many levels) |
| `--continuation-step` | `0.5` | log g step of each continuation level |
| `--scale-species` |  | diagnostic: scale one species' line opacity (repeatable) |
| `--skip-first-attempt` | flag | for retries of known failures: start directly with log g continuation |
| `--give-up-after` |  | stop after this many iterations if the undamped step stays above 100 K (default 15 when continuation is on; 0 never) |
| `--output` | required | output file |

### `giantlayers-atmos tables`

| Option | Default | Meaning |
| --- | --- | --- |
| `--abundances` |  | JSON {element: log eps} or a MARCS .mod (default GS98) |
| `--metallicity` | `0.0` | [M/H] scaling |
| `--alpha` | `0.0` | [alpha/M] enhancement |
| `--set` |  | override, e.g. C=8.2 |
| `--vmic` | `2.0` | microturbulence (km/s) |
| `--synspec` |  | Synspec-format line lists (.gz ok) |
| `--kurucz` |  | Kurucz molecular .asc lists |
| `--kurucz-replaces` | flag | Kurucz lists replace Synspec lists of the same molecule |
| `--exomol-xsec` |  | ExoMol xsec.TauREx.h5 cross-sections, e.g. C2H2=12C2-1H2__aCeTY.R15000_0.3-50mu.xsec.TauREx.h5 |
| `--exomol-lines` |  | ExoMol line list (.states, .trans, optional nuclear-spin degeneracy); replaces other lists for that species |
| `--only` |  | build tables only for these species |
| `--resolution` | `20000.0` | resolving power of the sampling grid |
| `--output` | required | output file |

### `giantlayers-atmos startgrid`

| Option | Default | Meaning |
| --- | --- | --- |
| `MODELS...` (positional) | required | .mod files (MARCS or GiantLayers) |
| `--exclude` |  | text file of file names to skip (e.g. hole substitutes) |
| `--output` | required | output file |
