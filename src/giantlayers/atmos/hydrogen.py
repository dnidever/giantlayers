"""Hydrogen line opacity with quasi-static (Holtsmark) Stark broadening.

Hydrogen lines are broadened by the linear Stark effect, which the generic
Voigt treatment of the metal lines cannot describe: their far wings fall as
Δλ^(-5/2) and grow with n_e^(2/3).  In the deep layers of cool giants
(T ≳ 7000 K) the overlapping Balmer and Paschen wings are a significant part
of the Rosseland mean.

The profile is the Holtsmark distribution of the normal field
F0 = 1.2536e-9 n_e^(2/3) (esu) mapped to wavelength with Griem's (1960)
mean Stark coefficient K = 5.5e-5 (n_u n_l)^4/(n_u² − n_l²) Å/esu, combined
with the Doppler core.
"""

import math

import numpy as np
from numba import njit, prange

from .linetables import (AMU, C_CM, EV_K, HC_K_ANGSTROM, K_B, LINE_STRENGTH, condition_grid,
                         reference_conditions, species_floor)

RYDBERG_EV = 13.598434
F0_COEFF = 1.2536e-9


def holtsmark_table(n=600):
    """Holtsmark H(β) normalised to ∫_0^∞ H dβ = 1 on a log β grid."""
    from scipy.integrate import quad
    beta = np.logspace(-3, 3, n)
    values = np.empty(n)
    for i, b in enumerate(beta):
        if b > 30.0:
            x = b**-1.5
            values[i] = 1.496 * b**-2.5 * (1 + 5.107 * x + 14.43 * x * x)
        else:
            f = lambda x: x * math.exp(-x**1.5)
            v, _ = quad(f, 0, 60.0, weight="sin", wvar=b, limit=400)
            values[i] = 2 * b / math.pi * v
    return np.log(beta), np.log(np.maximum(values, 1e-300))


_LB, _LH = None, None


def _table():
    global _LB, _LH
    if _LB is None:
        _LB, _LH = holtsmark_table()
    return _LB, _LH


@njit(cache=True)
def _holtsmark(beta, lb, lh):
    if beta <= 0.0:
        return 0.0
    x = math.log(beta)
    if x <= lb[0]:
        # H ∝ β² for small β
        return math.exp(lh[0] + 2 * (x - lb[0]))
    if x >= lb[-1]:
        return 1.496 * beta**-2.5
    step = lb[1] - lb[0]
    i = int((x - lb[0]) / step)
    i = min(max(i, 0), lb.shape[0] - 2)
    f = (x - lb[i]) / step
    return math.exp((1 - f) * lh[i] + f * lh[i + 1])


@njit(cache=True, parallel=True)
def build_hydrogen(log_lambda0, resolution, n_lambda, wavelength, log_gf, lower_ev, n_low, n_up,
                   temps, partition, electron_density, microturbulence, floors, lb, lh,
                   max_rel_offset):
    ncond = temps.shape[0]
    result = np.zeros((ncond, n_lambda), dtype=np.float32)
    for c in prange(ncond):
        out = np.zeros(n_lambda)
        t = temps[c]
        kt_ev = t / EV_K
        vrel = math.sqrt(2 * K_B * t / (1.008 * AMU) + microturbulence**2) / C_CM
        f0 = F0_COEFF * electron_density[c]**(2.0 / 3.0)
        for i in range(wavelength.shape[0]):
            lam0 = wavelength[i]
            stim = -math.expm1(-HC_K_ANGSTROM / (lam0 * t))
            # integrated cross section in cm² Å: (π e²/mc) gf λ²/c × 1e8 …
            # LINE_STRENGTH is per unit frequency; convert with λ²/c (Å).
            strength = (LINE_STRENGTH * 10.0**log_gf[i] * math.exp(-lower_ev[i] / kt_ev)
                        * stim / partition[c]) * (lam0 * lam0 * 1e-8 / C_CM)
            nl = n_low[i]
            nu = n_up[i]
            kst = 5.5e-5 * (nl * nu)**4 / (nu * nu - nl * nl)
            dl_stark = kst * f0                      # Å
            dl_dop = lam0 * vrel                     # Å (1/e half width)
            peak = strength * max(1.0 / (1.7724538509 * dl_dop), 0.3 / max(dl_stark, 1e-30))
            if peak < floors[c]:
                continue
            j0 = int(round((math.log(lam0) - log_lambda0) * resolution))
            jmax = int(math.ceil(math.log1p(max_rel_offset) * resolution))
            for direction in (-1, 1):
                start = j0 if direction == 1 else j0 - 1
                for step in range(jmax):
                    j = start + direction * step
                    if j < 0 or j >= n_lambda:
                        break
                    lam = math.exp(log_lambda0 + j / resolution)
                    d = abs(lam - lam0)
                    g = math.exp(-(d / dl_dop)**2) / (1.7724538509 * dl_dop)
                    h = 0.5 * _holtsmark(d / dl_stark, lb, lh) / dl_stark
                    # Doppler core where it dominates; Stark (quasi-static) wings.
                    phi = max(g, h)
                    v = strength * phi
                    if v < floors[c] and d > 3 * dl_dop:
                        break
                    out[j] += v
        for k in range(n_lambda):
            result[c, k] = out[k]
    return result


def principal_numbers(lower_ev, upper_ev):
    n_low = np.rint(1.0 / np.sqrt(np.maximum(1 - lower_ev / RYDBERG_EV, 1e-12))).astype(np.int64)
    n_up = np.rint(1.0 / np.sqrt(np.maximum(1 - upper_ev / RYDBERG_EV, 1e-12))).astype(np.int64)
    return n_low, n_up


def build_species_hydrogen(lines, grid, chemistry, abundances, microturbulence_kms=2.0,
                           kappa_floor=3e-7, max_rel_offset=0.3, max_upper=40):
    """Table like ``linetables.build_species`` for H I lines."""
    temps, log_p = condition_grid("atom")
    cond_t, cond_q, cond_ne, _ = reference_conditions(temps, log_p, chemistry, abundances, "H")
    floor = species_floor("H", chemistry, abundances, kappa_floor)
    resolution = 1.0 / math.log(grid[1] / grid[0])
    n_low, n_up = principal_numbers(lines["lower_ev"], lines["upper_ev"])
    sel = (n_up > n_low) & (n_up <= max_upper) & (lines["wavelength"] > grid[0] / 1.3) \
        & (lines["wavelength"] < grid[-1] * 1.3)
    lb, lh = _table()
    table = build_hydrogen(math.log(grid[0]), resolution, len(grid), lines["wavelength"][sel],
                           lines["log_gf"][sel], lines["lower_ev"][sel], n_low[sel], n_up[sel],
                           cond_t, cond_q, cond_ne, microturbulence_kms * 1e5,
                           np.full(len(cond_t), floor), lb, lh, max_rel_offset)
    with np.errstate(divide="ignore"):
        logs = np.log10(np.maximum(table, 1e-38)).astype(np.float16)
    return temps, log_p, logs.reshape(len(temps), len(log_p), len(grid)), floor
