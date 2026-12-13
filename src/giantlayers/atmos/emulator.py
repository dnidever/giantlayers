"""Neural-network emulator of converged temperature structures, for starting guesses.

A small fully connected network maps (T_eff, log g, [M/H], [α/M], [C/M]) to
T(τ_R)/T_eff on the start-grid log τ_R mesh (-5 to +2 in steps of 0.1).  It is
trained by ``tools/train_emulator.py`` on converged MARCS and GiantLayers
models and saved as an ``.npz`` of plain arrays, so evaluating it needs only
numpy.  It has the same ``start_temperature`` interface as
:class:`giantlayers.atmos.startgrid.StartGrid`, and ``--start-grid`` accepts
either kind of file.

Inputs besides the five parameters:

* log10(C/O), and a smooth step in it, so the network can follow the sharp
  change of the structure at C/O = 1;
* a source flag (0 = MARCS, 1 = GiantLayers) and a geometry flag
  (0 = spherical, 1 = plane-parallel).  The training data never have MARCS and
  GiantLayers models at the same point, so the flags let the network learn the
  difference between the codes as a smooth function instead of a seam along
  every MARCS hole.  Starting guesses are evaluated as spherical and, by
  default, as GiantLayers; a file saved with ``default_source=0`` evaluates
  them as MARCS-like instead, which is safer far from any GiantLayers
  training model.

Which flag a starting guess uses can also depend on (T_eff, log g): a file may
carry ``gl_mask``, the outline of the GiantLayers training footprint, or the
older rectangular ``gl_box``.  Inside the footprint the guess is GiantLayers-like
and outside it MARCS-like.
"""

import numpy as np

SOLAR_LOG_C_O = 8.39 - 8.66          # MARCS (Grevesse et al. 2007) solar mixture


def features(params, source=1.0, plane_parallel=0.0):
    """Network inputs for an (n, 5) array of (Teff, log g, [M/H], [α/M], [C/M])."""
    p = np.atleast_2d(np.asarray(params, dtype=float))
    n = len(p)
    log_co = p[:, 4] - p[:, 3] + SOLAR_LOG_C_O
    src = np.broadcast_to(np.asarray(source, dtype=float), (n,))
    pp = np.broadcast_to(np.asarray(plane_parallel, dtype=float), (n,))
    return np.column_stack([
        (np.log10(p[:, 0]) - 3.6) / 0.15,
        (p[:, 1] - 1.5) / 1.5,
        (p[:, 2] + 0.75) / 1.0,
        p[:, 3] / 0.6,
        p[:, 4] / 0.6,
        log_co / 0.6,
        np.tanh(log_co / 0.05),
        src,
        pp,
    ])


def _silu(x):
    return x / (1.0 + np.exp(-x))


class Emulator:
    """Evaluate a network saved by ``tools/train_emulator.py``."""

    def __init__(self, path):
        d = np.load(path)
        if "emulator" not in d.files or "emulator_full" in d.files:
            raise ValueError(f"{path} is not a start-guess emulator file")
        n = int(d["n_layers"])
        self.weights = [d[f"W{i}"].astype(float) for i in range(n)]
        self.biases = [d[f"b{i}"].astype(float) for i in range(n)]
        self.y_mean = d["y_mean"].astype(float)
        self.y_std = d["y_std"].astype(float)
        self.log_tau = d["log_tau"].astype(float)
        # source flag used for starting guesses: 1 = GiantLayers (default);
        # 0 = MARCS-like, for parameters far from any GiantLayers training model
        self.source = float(d["default_source"]) if "default_source" in d.files else 1.0
        # optional (Teff, log g) box covered by the GiantLayers training models:
        # outside it, starts are MARCS-like (source 0) unless default_source is set
        self.gl_box = (d["gl_box"].astype(float) if "gl_box" in d.files
                       and "default_source" not in d.files else None)
        # optional footprint outline, rows of (Teff, log g min, log g max) sorted
        # by Teff; takes precedence over gl_box
        self.gl_mask = (d["gl_mask"].astype(float) if "gl_mask" in d.files
                        and "default_source" not in d.files else None)

    def ratio(self, params, source=1.0, plane_parallel=0.0):
        """T/T_eff on ``self.log_tau`` for an (n, 5) parameter array."""
        x = features(params, source, plane_parallel)
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < len(self.weights) - 1:
                x = _silu(x)
        return x * self.y_std + self.y_mean

    def source_for(self, teff, logg):
        """Source flag for a starting guess at (teff, logg): 1 GiantLayers, 0 MARCS."""
        if self.gl_mask is not None:
            return 1.0 if in_footprint(self.gl_mask, teff, logg) else 0.0
        if self.gl_box is not None:
            t0, t1, g0, g1 = self.gl_box
            return 1.0 if (t0 <= teff <= t1 and g0 <= logg <= g1) else 0.0
        return self.source

    def start_temperature(self, log_tau, teff, logg, mh=0.0, am=0.0, cm=0.0, k=None):
        """T(log_tau) for these parameters; the distance is NaN (no nearest model)."""
        src = self.source_for(teff, logg)
        r = self.ratio([[teff, logg, mh, am, cm]], src)[0]
        return teff * np.interp(log_tau, self.log_tau, r), float("nan")


def in_footprint(mask, teff, logg, tol=1e-3):
    """Whether (teff, logg) lies inside a footprint outline.

    ``mask`` has rows (Teff, log g min, log g max) sorted by Teff.  Between two
    rows the log g limits are interpolated linearly in Teff; both edges are
    inclusive, within ``tol``.  Outside the Teff range of the rows it is False.
    """
    mask = np.asarray(mask, dtype=float)
    t = mask[:, 0]
    if not (t[0] - tol <= teff <= t[-1] + tol):
        return False
    lo = np.interp(teff, t, mask[:, 1])
    hi = np.interp(teff, t, mask[:, 2])
    return bool(lo - tol <= logg <= hi + tol)


def is_emulator(path):
    try:
        with np.load(path) as d:
            # a full-atmosphere emulator (giantlayers.atmos.fullemu) is not a start guess
            return "emulator" in d.files and "emulator_full" not in d.files
    except Exception:
        return False
