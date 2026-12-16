# Emulators

GiantLayers ships two neural-network emulators trained on its own converged models and on the APOGEE MARCS grid:

- the **start-guess emulator** gives T(τ_R)/T_eff, and `giantlayers-atmos model` uses it as its default starting structure;
- the **full-atmosphere emulator** gives every column of a MARCS-format model, for when an approximate model is enough.

Both are stored as `.npz` files of plain arrays in `giantlayers.data` and need only numpy to evaluate.
They were trained on the 134 780 converged 1 M☉ models of GiantLayers grid v1 (see [Model grids](grids.md)) and 383 701 MARCS models.
The GiantLayers models are weighted five times more than the MARCS models.

## Inputs

The five model parameters are T_eff, log g, [M/H], [α/M] and [C/M].
The network also sees log(C/O) and a smooth step in it at C/O = 1, where the structure changes sharply.
Two flags tell it the source (1 = GiantLayers, 0 = MARCS) and the geometry.
Because the two codes never computed the same point, the source flag lets the network learn their difference as a smooth function, instead of a seam along every MARCS hole.
Inside the T_eff–log g footprint of the GiantLayers training models, the emulators answer as GiantLayers; outside it, they answer as MARCS.

## Start-guess emulator (`atmos_emulator.npz`)

The network has three hidden layers of 256 units and outputs T/T_eff on 71 points from log τ_R = −5 to +2.
It is the default start: `--start-grid auto` uses it.
Other choices:

- `--start-grid none` uses the built-in templates.
- `--start-grid index.npz` interpolates in an index of your own converged models. Build one with `giantlayers-atmos startgrid MODELS... --output index.npz`.
- `--start model.mod` starts from a given model.

The table gives the accuracy at whole (T_eff, log g) nodes held out from training. The values are the RMS temperature error over log τ −4…0, as median / 90th percentile.

| Version | Cool-core nodes | Extension nodes |
| --- | --- | --- |
| Interpolated start (inverse distance) | 49.6 / 144.9 K | 8.9 / 24.8 K |
| v2 | 4.6 / 10.8 K | 1.6 / 3.0 K |
| v3 (in 0.2.x) | 4.0 / 9.3 K | 1.4 / 2.6 K |

From an emulator start, models converge in a median of 6–7 iterations, about half the cost of an interpolated start.
The converged structure agrees with the one from an interpolated start to a median of 0.5 K: the start changes the cost, not the answer.

From Python:

```python
import numpy as np
from giantlayers.atmos.emulator import Emulator
from giantlayers.atmos.fullemu import default_path

emu = Emulator(default_path("atmos_emulator.npz"))
log_tau = np.arange(-5, 2.01, 0.1)
T, _ = emu.start_temperature(log_tau, teff=3600, logg=0.5, mh=0.0, am=0.0, cm=0.0)
```

## Full-atmosphere emulator (`atmos_full_emulator.npz`, `atmos_full_emulator_cool.npz`)

The main network has four hidden layers of 512 units.
It predicts the 45 depth-dependent columns of a MARCS-format model on the standard 56-point grid: T, P_e, P_g, P_rad, κ_Ross, density, μ, convective velocity and flux, RHOX and the 32 partial pressures.
A second network, trained only on models with T_eff ≤ 3800 K, is used below 3400 K and blended linearly with the main one up to 3700 K.

Accuracy on 14 580 held-out models, as median / 90th percentile of |ΔT| (from the main network):

| log τ_R | Emulator | Linear interpolation between nodes |
| --- | --- | --- |
| −5 to −3 | 3.7 / 12.1 K | 9.8 / 50.6 K |
| −3 to −1 | 1.9 / 7.2 K | 6.0 / 41.5 K |
| −1 to +1 | 2.0 / 6.9 K | 3.2 / 18.1 K |
| +1 to +2 | 7.1 / 20.8 K | 4.3 / 19.4 K |

Below 3300 K the cool network gives a median RMS of 4.0 K over log τ −4…0.
Pressures and densities are good to 0.004–0.01 dex, and molecular partial pressures typically to 0.01–0.05 dex.
In APOGEE-band SynSpec spectra (R = 22 500), emulated and computed models differ by a median of 0.0006 in normalized flux (90th percentile 0.0023, worst 0.0043 at 2900–3100 K and log g 0).
For the coolest, most extreme models, compute the model when accuracy matters.

```python
from giantlayers.atmos.fullemu import FullEmulator

fe = FullEmulator()                     # packaged main + cool networks
cols = fe.predict([[3600, 0.5, 0.0, 0.0, 0.0]])
T = cols["T"][0]                        # on fe.log_tau, the 56-point MARCS grid
fe.write_mod([3600, 0.5, 0.0, 0.0, 0.0], "emulated.mod", ref_mod="solar_reference.mod")
```

`write_mod` writes a complete `.mod` file.
Header values that follow from the inputs (radius for 1 M☉, flux, luminosity, abundances scaled from `ref_mod`) are computed rather than predicted.
Passing `source=0.0` or `source=1.0` to `predict` forces MARCS-like or GiantLayers-like output.
