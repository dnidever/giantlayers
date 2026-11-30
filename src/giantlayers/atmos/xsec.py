"""Opacity tables from precomputed ExoMol cross-sections.

For polyatomic molecules whose line lists have billions of transitions
(C2H2, C3, and also HCN), ExoMol publishes temperature- and
pressure-dependent cross-sections (the TauREx ``xsec.TauREx.h5`` files,
R = 15000 over 0.3–50 µm).  This module interpolates them onto the
opacity-sampling grid and writes a table in the same format as the
line-list tables.
"""
import numpy as np

from .linetables import condition_grid


def read_exomol_xsec(path):
    """Return (T [K], P [bar], wavenumber [cm⁻¹], σ [cm²/molecule] (P, T, ν))."""
    import h5py

    with h5py.File(path, "r") as f:
        return (np.array(f["t"]), np.array(f["p"]), np.array(f["bin_edges"]),
                np.array(f["xsecarr"]))


def build_species_xsec(path, grid, log_p=None, floor=1e-35):
    """Opacity table (log10 σ per molecule) on ``grid`` (Å, vacuum).

    Temperatures follow :func:`condition_grid`; below and above the ExoMol
    temperature range the nearest table is used.  The pressure closest to
    ``log_p`` (dyn cm⁻², default the molecular table pressure) is used.
    """
    temps, lp = condition_grid("molecule")
    if log_p is None:
        log_p = float(lp[0])
    t, p, nu, sig = read_exomol_xsec(path)
    ip = int(np.argmin(np.abs(np.log10(p) + 6.0 - log_p)))
    lsig = np.log10(np.maximum(sig[ip], floor))        # (T, ν)
    order = np.argsort(nu)
    nu = nu[order]
    lsig = lsig[:, order]
    target = 1e8 / np.asarray(grid, float)              # cm⁻¹
    inside = (target >= nu[0]) & (target <= nu[-1])
    out = np.full((len(temps), 1, len(grid)), -60.0)
    for k, temp in enumerate(temps):
        tc = min(max(temp, t[0]), t[-1])
        j = int(np.clip(np.searchsorted(t, tc) - 1, 0, len(t) - 2))
        w = (tc - t[j]) / (t[j + 1] - t[j])
        row = (1 - w) * lsig[j] + w * lsig[j + 1]
        vals = np.interp(target[inside], nu, row)
        vals = np.where(vals > np.log10(floor) + 0.01, vals, -60.0)
        out[k, 0, inside] = vals
    return temps, np.array([log_p]), out, floor
