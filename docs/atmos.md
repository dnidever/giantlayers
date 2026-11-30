# Opacity-sampling solver (`giantlayers.atmos`)

`giantlayers.atmos` is a MARCS-like model atmosphere code for cool giants. Models are 1D, LTE, and hydrostatic, in radiative plus convective (mixing-length) equilibrium, with spherical or plane-parallel geometry. It works on the standard 56-point MARCS Rosseland optical-depth grid and writes MARCS `.mod` files.

It is independent of the older knot-fitting solver (`giantlayers` command), and it is the one to use when the goal is to reproduce MARCS.

## Physics

| Part | Treatment |
| --- | --- |
| Chemistry | `lte_chemistry.Thermochemistry`: neutral and singly ionized atoms, H⁻ and 23 molecules (CO, H₂O, TiO, CN, …) |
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
  --synspec gfATO.19.gz gfMOLsun.20.gz gfTiO.20.gz H2O-8.20.gz \
  --kurucz cnax.asc cnbx.asc coax.asc coxx.asc chax.asc chbx.asc chcx.asc ohnew.asc nh.asc \
           mgh.asc sihnew.asc sioxx.asc c2ax.asc c2ba.asc c2da.asc c2ea.asc \
  --kurucz-replaces
```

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
* The start is a built-in line-blanketed T(τ)/T_eff template (3500 K and 4500 K templates blended by T_eff); `--start model.mod` uses another model, scaled to the new T_eff.
* An iteration takes about 30 s with the full grid on four cores, and models converge in 5–10 iterations.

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
| 3500 / 1.0 | 0 | 0 | +0.50 | does not converge (C/O ≈ 1.7) | 21 / 51 K |

Notes:

* At 4000 / 1.5 with [C/M] = +0.5 the outermost layer is 69 K hotter than MARCS; the rest of the atmosphere agrees.
* The 3500 / 1.0, [C/M] = +0.5 model is a carbon star. Its upper layers run away because HCN, C₂H₂ and C₃ line opacity is missing. These molecules are in the chemistry but have no line tables yet.
* The TiO-rich upper layers of cool models can have two radiative-equilibrium solutions, a hot one and a cool one. That is why the start blends 3500 K and 4500 K templates by T_eff. With the 4500 K template alone, 3500 / 1.0 at [α/M] = +0.5 settled on the hot solution and was 185 K RMS off MARCS.

## Known differences from MARCS

* **Opacity.** κ_Ross at the MARCS structure is 4–8% below MARCS, but within ±5% of Kurucz's ATLAS9 Rosseland tables (−3% at 5000 K, −5% at 7000 K).
  * Sampling is converged to below 1%, and the wing cut and line floor change κ by less than 0.1%, so the difference is in the line data.
  * Raising all line opacity by 15% changes T(τ_R) by only 1–2 K and P_g by about 3%.
* **Carbon stars.** There are no HCN, C₂H₂ or C₃ line lists yet, so models with C/O > 1 at T_eff ≲ 3500 K are not supported.
* **Hydrogen lines.** These use a quasi-static approximation. MARCS uses HLINOP-type profiles.
