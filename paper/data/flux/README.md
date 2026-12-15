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

- **Not done: the low-resolution 3000 Å – 2.5 µm comparison.** The SynSpec setup on Tempest has line lists only for
  the APOGEE band (atomic, molecular and H2O lists cut to 15,140–16,960 Å). A broadband synthesis needs broadband
  atomic and molecular line lists that are not installed; a continuum-only run would miss the molecular bands that
  matter here. Options: fetch broadband lists for SynSpec, or compare GL's own opacity-sampled emergent flux with the
  MARCS `.flx` fluxes.
- Cost: 4 GL models 0.56 core-hours, 8 spectra 0.15 core-hours.
