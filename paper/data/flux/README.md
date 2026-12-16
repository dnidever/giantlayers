# Emergent flux: GiantLayers 0.2.1 vs MARCS, four solar reference models (2026-12-15)

- **Models:** 3500 K / log g 1.0, 4000/1.5, 4500/2.0, 5000/2.0, [M/H] = 0, ξ = 2 km/s, 1 M☉, spherical.
  GL: giantlayers 0.2.1 (03420a1), default settings, emulator start, 0.5 K criterion; all converged in 5–6 iterations.
  MARCS: `MARCS_v3_2016/mod_z+0.00/s<T>_g<g>_m1.0_t02_x3_z+0.00_a+0.00_c+0.00...mod`.
- **Spectra:** the SynSpec setup of the paper's SynSpec tests (`runs/synspec_tests/src/run_synspec.py`: DR17 line lists,
  0.005 Å sampling, DR17 vmicro(log g), R = 22,500 Gaussian, normalized by SynSpec's own continuum, air log-λ grid
  6e-6 over 15140–16960 Å). Each structure goes in as (RHOX, T, ρ, μ, n_e) read from its `.mod` file.
- **Files** `apogee_t<T>_g<g>.txt`: wavelength, normalized flux GL, normalized flux MARCS, GL − MARCS, continuum GL/MARCS.
- **Result** over 15,200–16,900 Å:

  | model | normalized flux GL − MARCS: RMS | max abs | continuum GL/MARCS: median (min–max) |
  |---|---|---|---|
  | 3500 / 1.0 | 0.0033 | 0.0158 | 0.986 (0.982–0.988) |
  | 4000 / 1.5 | 0.0015 | 0.0061 | 0.988 (0.985–0.990) |
  | 4500 / 2.0 | 0.0011 | 0.0058 | 0.991 (0.989–0.992) |
  | 5000 / 2.0 | 0.0007 | 0.0031 | 0.993 (0.991–0.993) |

- **Low resolution, 3000 Å – 2.5 µm: structures compared with the same transfer and opacities.** No MARCS `.flx`
  files are available here, so this is **not** a comparison of the two codes' own emergent fluxes. Instead both
  structures, the GL 0.2.1 model and the MARCS `.mod`, go through **GL 0.2.1's own opacity sampling and spherical
  transfer** (`flux_fixed.py`): GL takes the model's T(τ_R) (`--start`), builds the pressures and radius from its
  own hydrostatic equilibrium, solves the transfer twice on that fixed structure (the second time with the
  Eddington factors of the first) and records the surface flux; nothing is iterated. So the ratio isolates the
  effect of the T(τ) difference, as the SynSpec test does in the H band; differences in the two codes' opacities
  and line data, and MARCS's own pressures, do not enter. GL samples 101,505 wavelengths; the flux r_top²·H_surface
  is averaged in R = 1000 bins (`cmp_fx.py`).
  Files `broadband_t<T>_g<g>.txt` (bin centre, ratio GL/MARCS, points per bin) and `summary_broadband.txt`.

  | model | bolometric | 3000–5000 Å | 5000–10000 Å | J (1.10–1.35 µm) | H (1.45–1.80 µm) | K (1.95–2.40 µm) |
  |---|---|---|---|---|---|---|
  | 3500 / 1.0 | 0.993 | 0.966 (0.899–0.993) | 0.963 (0.889–0.996) | 0.998 (0.996–0.999) | 1.000 (0.996–1.001) | 1.000 (0.998–1.001) |
  | 4000 / 1.5 | 1.002 | 1.009 (1.005–1.035) | 1.004 (1.002–1.013) | 1.002 (1.001–1.002) | 1.001 (1.001–1.002) | 1.001 (1.001–1.004) |
  | 4500 / 2.0 | 1.003 | 1.010 (1.005–1.105) | 1.002 (1.001–1.010) | 1.002 (1.001–1.003) | 1.003 (1.002–1.003) | 1.002 (1.001–1.005) |
  | 5000 / 2.0 | 1.005 | 1.014 (1.006–1.120) | 1.004 (1.001–1.010) | 1.003 (1.001–1.005) | 1.004 (1.003–1.005) | 1.003 (1.002–1.010) |

  Median over the R = 1000 bins in each band, with the range in brackets. In the infrared the two structures give
  the same flux to 0.5% or better. In the optical the 3500 K GL structure gives 3–4% less flux (down to 11% in the
  molecular bands), and the warmer ones 0.2–1.4% more (up to 12% in single blue bins).
- Cost: 4 GL models 0.56 core-hours, 8 spectra 0.15 core-hours, 8 fixed-structure flux runs 0.35 core-hours.
