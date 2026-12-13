"""Starting temperature structures interpolated from a grid of converged models.

``build_index`` reads MARCS-format ``.mod`` files (MARCS itself or
GiantLayers output), records each model's parameters and T(τ_R)/T_eff on a
common log τ grid, and saves them to an ``.npz`` index.  ``start_temperature``
returns an inverse-distance-weighted mean of the nearest models in
(T_eff, log g, [M/H], [α/M], [C/M]); the weights use the scales below, so
one step of 250 K in T_eff counts like 0.5 dex in log g or [M/H].
"""

import math
from pathlib import Path

import numpy as np

LOG_TAU = np.round(np.arange(-5.0, 2.0001, 0.1), 2)
SCALES = np.array([250.0, 0.5, 0.5, 0.4, 0.5])   # Teff, log g, [M/H], [α/M], [C/M]
SOLAR_C_MINUS_FE = 8.39 - 7.45                    # MARCS (Grevesse et al. 2007) solar mixture


def model_parameters(doc):
    """(Teff, log g, [M/H], [α/M], [C/M]) from a MARCS document."""
    teff = float(doc.header[1].split()[0])
    logg = math.log10(float(doc.header[3].split()[0]))
    parts = doc.header[6].split()
    mh, am = float(parts[0]), float(parts[1])
    c, fe = doc.abundances[5], doc.abundances[25]
    cm = (c - fe) - SOLAR_C_MINUS_FE
    return teff, logg, mh, am, cm


def build_index(paths, output, exclude=()):
    """Read ``paths`` (.mod files) into an index ``output`` (.npz).

    ``exclude`` holds file names (no directory) to skip, e.g. the models
    that a grid's hole files list as substitutes."""
    from ..marcs_writer import read_document
    skip = {Path(p).name for p in exclude}
    params, ratios, names = [], [], []
    for path in paths:
        path = Path(path)
        if path.name in skip:
            continue
        try:
            doc = read_document(path)
            p = model_parameters(doc)
            lt = np.array([r[0] for r in doc.structure])
            t = np.array([r[3] for r in doc.structure])
        except Exception as err:   # unreadable or truncated file
            print(f"skipped {path.name}: {err}")
            continue
        if lt[0] > LOG_TAU[0] + 0.3 or lt[-1] < 1.0 or not np.all(np.isfinite(t)):
            continue
        ratios.append(np.interp(LOG_TAU, lt, t) / p[0])
        params.append(p)
        names.append(path.name)
    np.savez_compressed(output, params=np.array(params), ratios=np.array(ratios, np.float32),
                        log_tau=LOG_TAU, names=np.array(names))
    return len(params)


class StartGrid:
    def __init__(self, path):
        d = np.load(path)
        self.params = d["params"]
        self.ratios = d["ratios"].astype(float)
        self.log_tau = d["log_tau"]
        self.names = d["names"]

    def nearest(self, teff, logg, mh=0.0, am=0.0, cm=0.0, k=6):
        x = np.array([teff, logg, mh, am, cm])
        d = np.sqrt((((self.params - x) / SCALES)**2).sum(axis=1))
        # On a regular grid the k-th and (k+1)-th neighbours often tie
        # (e.g. ±100 K).  Take every model tied with the k-th, so the start
        # does not depend on how the sort orders equal keys (numpy's SIMD
        # sorts differ between CPU types).
        order = np.argsort(d, kind="stable")
        if len(order) > k:
            dk = d[order[k - 1]]
            n = int(np.count_nonzero(d[order] <= dk * (1 + 1e-9) + 1e-12))
            order = order[:max(k, n)]
        return order, d[order]

    def start_temperature(self, log_tau, teff, logg, mh=0.0, am=0.0, cm=0.0, k=6):
        """T(log_tau) for these parameters, and the distance to the nearest model."""
        idx, d = self.nearest(teff, logg, mh, am, cm, k)
        if d[0] < 1e-6:
            w = (d < 1e-6).astype(float)
        else:
            w = 1.0 / d**2
        ratio = (w[:, None] * self.ratios[idx]).sum(axis=0) / w.sum()
        return teff * np.interp(log_tau, self.log_tau, ratio), float(d[0])
