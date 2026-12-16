# GiantLayers

GiantLayers computes one-dimensional, hydrostatic, line-blanketed LTE model atmospheres for cool giant stars. It is installable with `pip install "giantlayers[atmos]"`.

The main solver, `giantlayers-atmos`, follows the physical model of MARCS:

- opacity sampling at 101 505 wavelengths;
- per-species line tables, so any abundance mixture can be computed;
- spherical radiative transfer;
- chemical equilibrium with 29 molecules;
- mixing-length convection.

It writes MARCS `.mod` files. It agrees with 92 APOGEE MARCS models to a median of 13 K RMS over log τ_R −4 to 0. It has converged every point of a 134 865-model grid of cool giants, including all the points where the APOGEE MARCS grid has no model.

- [Opacity-sampling solver](atmos.md): line tables, computing a model, speed and GPUs, and validation against MARCS and ATLAS9.
- [Converging hard models](convergence.md): failure modes of cool, low-gravity giants and the option that fixes each.
- [Emulators](emulators.md): the neural-network start guess and the full-atmosphere emulator.
- [Model grids](grids.md): GiantLayers grid v1.

The older knot-fitting solver (the `giantlayers` command) works on a radial column-mass grid and remains available. These pages document it:

- [How it works](how-it-works.md)
- [Quickstart](quickstart.md)
- [Advanced usage](advanced.md)
- [Spherical model](spherical.md)
- [Validation](validation.md)
