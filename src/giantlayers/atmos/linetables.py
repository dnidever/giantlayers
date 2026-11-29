"""Per-species opacity-sampling line cross sections.

For each absorbing species the table holds the LTE line cross section per
particle of that species (cm²), including the Boltzmann factor, the
partition function and stimulated emission, sampled on a fixed wavelength
grid as a function of temperature and, for atoms, gas pressure (which sets
the collisional damping).  At run time the line opacity of a layer is

    κ_line(λ) = Σ_s n_s σ_s(λ; T, P) / ρ

so any abundance mixture is handled through the chemical equilibrium.
This follows the MARCS approach of species-by-species opacity sampling.
"""

import math
from pathlib import Path

import numpy as np

try:
    import numba
    njit = numba.njit
    prange = numba.prange
except ImportError:  # pragma: no cover - numba is required to build tables
    numba = None
    def njit(*args, **kwargs):
        def wrap(f):
            return f
        return wrap if not (args and callable(args[0])) else args[0]
    prange = range

C_CM = 2.99792458e10
K_B = 1.380649e-16
AMU = 1.66053906660e-24
LINE_STRENGTH = 0.0265400886  # π e²/(m_e c) in cm² Hz
HC_K_ANGSTROM = 1.438776877e8  # hc/k in Å K
EV_K = 11604.518


def wavelength_grid(start=1250.0, stop=2.0e5, resolution=20000.0, knee=2.5e5):
    """Logarithmic opacity-sampling grid in vacuum Å."""
    n = int(math.ceil(math.log(stop / start) * resolution)) + 1
    return start * np.exp(np.arange(n) / resolution)


@njit(cache=True, fastmath=True)
def _voigt(a, v):
    """Humlíček (1982) W4 approximation to the Voigt function H(a, v)."""
    s = abs(v) + a
    t_re = a
    t_im = -v
    # t = a - i v
    if s >= 15.0:
        # w = t*0.5641896/(0.5+t²)
        t2_re = t_re*t_re - t_im*t_im
        t2_im = 2*t_re*t_im
        num_re = t_re*0.5641896
        num_im = t_im*0.5641896
        den_re = 0.5 + t2_re
        den_im = t2_im
    elif s >= 5.5:
        u_re = t_re*t_re - t_im*t_im
        u_im = 2*t_re*t_im
        # t*(1.410474 + u*0.5641896)/(0.75 + u*(3+u))
        a1_re = 1.410474 + u_re*0.5641896
        a1_im = u_im*0.5641896
        num_re = t_re*a1_re - t_im*a1_im
        num_im = t_re*a1_im + t_im*a1_re
        b_re = 3 + u_re
        b_im = u_im
        ub_re = u_re*b_re - u_im*b_im
        ub_im = u_re*b_im + u_im*b_re
        den_re = 0.75 + ub_re
        den_im = ub_im
    elif a >= 0.195*abs(v) - 0.176:
        # (16.4955+t*(20.20933+t*(11.96482+t*(3.778987+t*0.5642236))))/
        # (16.4955+t*(38.82363+t*(39.27121+t*(21.69274+t*(6.699398+t)))))
        n_re = 3.778987 + t_re*0.5642236
        n_im = t_im*0.5642236
        for c in (11.96482, 20.20933, 16.4955):
            r = t_re*n_re - t_im*n_im + c
            n_im = t_re*n_im + t_im*n_re
            n_re = r
        d_re = 6.699398 + t_re
        d_im = t_im
        for c in (21.69274, 39.27121, 38.82363, 16.4955):
            r = t_re*d_re - t_im*d_im + c
            d_im = t_re*d_im + t_im*d_re
            d_re = r
        num_re, num_im, den_re, den_im = n_re, n_im, d_re, d_im
    else:
        u_re = t_re*t_re - t_im*t_im
        u_im = 2*t_re*t_im
        # exp(u) - t*(36183.31-u*(3321.9905-u*(1540.787-u*(219.0313-u*(35.76683-u*(1.320522-u*0.56419))))))/
        #   (32066.6-u*(24322.84-u*(9022.228-u*(2186.181-u*(364.2191-u*(61.57037-u*(1.841439-u)))))))
        n_re = 1.320522 - u_re*0.56419
        n_im = -u_im*0.56419
        for c in (35.76683, 219.0313, 1540.787, 3321.9905, 36183.31):
            r = c - (u_re*n_re - u_im*n_im)
            n_im = -(u_re*n_im + u_im*n_re)
            n_re = r
        d_re = 1.841439 - u_re
        d_im = -u_im
        for c in (61.57037, 364.2191, 2186.181, 9022.228, 24322.84, 32066.6):
            r = c - (u_re*d_re - u_im*d_im)
            d_im = -(u_re*d_im + u_im*d_re)
            d_re = r
        tn_re = t_re*n_re - t_im*n_im
        tn_im = t_re*n_im + t_im*n_re
        q = d_re*d_re + d_im*d_im
        frac_re = (tn_re*d_re + tn_im*d_im)/q
        eu = math.exp(u_re)
        return eu*math.cos(u_im) - frac_re
    q = den_re*den_re + den_im*den_im
    return (num_re*den_re + num_im*den_im)/q


@njit(cache=True)
def _accumulate(log_lambda0, resolution, out, center, strength, doppler_v, damping_a, floor,
                max_steps):
    """Add one line to ``out`` on a uniform log-λ grid.

    ``strength`` is the cross section at the profile peak for H(a, v) = 1,
    and ``doppler_v`` is the Doppler width as a fraction of the line
    frequency.  The Voigt profile decreases monotonically away from the
    centre, so each wing is followed until it falls below ``floor``.
    """
    n = out.shape[0]
    x = (math.log(center) - log_lambda0) * resolution
    dstep = 1.0 / (resolution * doppler_v)  # grid step in Doppler widths
    first = int(math.ceil(x))
    # Red wing (increasing index): grid points at or beyond the centre.
    k = max(first, 0)
    stop = min(n, first + max_steps)
    while k < stop:
        v = (k - x) * dstep
        val = strength * _voigt(damping_a, v)
        if val < floor:
            break
        out[k] += val
        k += 1
    # Blue wing.
    k = min(first - 1, n - 1)
    stop = max(-1, first - 1 - max_steps)
    while k > stop:
        v = (x - k) * dstep
        val = strength * _voigt(damping_a, v)
        if val < floor:
            break
        out[k] += val
        k -= 1


@njit(cache=True, parallel=True)
def build_table(log_lambda0, resolution, n_lambda, wavelength, log_gf, lower_ev,
                gamma_rad, gamma_stark, gamma_vdw, mass_amu, temps, partition,
                electron_density, perturber_density, microturbulence, floors, wing_cut):
    """Cross section table with shape (n_conditions, n_lambda), float32.

    ``temps``, ``partition``, ``electron_density`` and ``perturber_density``
    have one entry per condition.
    """
    ncond = temps.shape[0]
    result = np.zeros((ncond, n_lambda), dtype=np.float32)
    lam_cm = wavelength * 1e-8
    max_steps = int(math.ceil(math.log1p(wing_cut) * resolution))
    for c in prange(ncond):
        out = np.zeros(n_lambda)
        t = temps[c]
        kt_ev = t / EV_K
        thermal = 2 * K_B * t / (mass_amu * AMU)
        vrel = math.sqrt(thermal + microturbulence * microturbulence) / C_CM
        scale_t = t / 10000.0
        for i in range(wavelength.shape[0]):
            nu = C_CM / lam_cm[i]
            dnu = nu * vrel
            stim = -math.expm1(-HC_K_ANGSTROM / (wavelength[i] * t))
            s = (LINE_STRENGTH * 10.0**log_gf[i] * math.exp(-lower_ev[i] / kt_ev)
                 * stim / partition[c]) / (dnu * 1.7724538509)
            if s < floors[c]:
                continue
            gr = gamma_rad[i]
            gam = 10.0**gr if gr != 0.0 else 2.223e15 / (wavelength[i] * wavelength[i])
            gs = gamma_stark[i]
            if gs != 0.0:
                gam += 10.0**gs * electron_density[c] * scale_t**(1.0/6.0)
            gw = gamma_vdw[i]
            if gw < 0.0:
                gam += 10.0**gw * perturber_density[c] * scale_t**0.3
            elif gw > 0.0:
                # Anstee-Barklem-O'Mara: integer part σ (a0²), fraction α.
                sigma = math.floor(gw)
                alpha = gw - sigma
                # HWHM w = (4/π)^(α/2) Γ((4-α)/2) v̄ σ (v̄/v0)^(-α) n_H, v0 = 10 km/s.
                vbar = math.sqrt(8 * K_B * t / math.pi * (1/1.008 + 1/mass_amu) / AMU)
                g = math.exp(math.lgamma((4.0 - alpha) / 2.0))
                cross = sigma * 2.80028e-17
                gam += (2 * (4/math.pi)**(alpha/2) * g * vbar * cross
                        * (vbar/1e6)**(-alpha) * perturber_density[c])
            a = gam / (4 * math.pi * dnu)
            _accumulate(log_lambda0, resolution, out, wavelength[i], s, vrel, a, floors[c],
                        max_steps)
        for k in range(n_lambda):
            result[c, k] = out[k]
    return result


def condition_grid(kind):
    """Temperatures (K) and log gas pressures (cgs) for the tables."""
    theta = np.linspace(5040 / 1700.0, 5040 / 11000.0, 17)
    temps = 5040.0 / theta
    if kind == "atom":
        return temps, np.array([0.0, 2.5, 5.0])
    return temps, np.array([2.5])


class SpeciesTable:
    """A loaded table for one species, interpolated in 1/T and log P."""

    def __init__(self, name, temps, log_pressures, log_sigma):
        self.name = name
        self.theta = 5040.0 / np.asarray(temps)
        self.log_p = np.asarray(log_pressures)
        self.log_sigma = log_sigma  # (nT, nP, nλ) float32, log10 cm²

    def __call__(self, temperature, log_pressure):
        th = 5040.0 / temperature
        it = int(np.clip(np.searchsorted(self.theta[::-1], th) - 1, 0, len(self.theta) - 2))
        # theta increases with index reversed; work with ascending theta
        th_axis = self.theta[::-1]
        ft = (th - th_axis[it]) / (th_axis[it + 1] - th_axis[it])
        ft = min(max(ft, 0.0), 1.0)
        i0 = len(self.theta) - 1 - it
        i1 = i0 - 1
        if len(self.log_p) == 1:
            row = (1 - ft) * self.log_sigma[i0, 0] + ft * self.log_sigma[i1, 0]
        else:
            ip = int(np.clip(np.searchsorted(self.log_p, log_pressure) - 1, 0, len(self.log_p) - 2))
            fp = (log_pressure - self.log_p[ip]) / (self.log_p[ip + 1] - self.log_p[ip])
            fp = min(max(fp, 0.0), 1.0)
            row = ((1 - ft) * ((1 - fp) * self.log_sigma[i0, ip] + fp * self.log_sigma[i0, ip + 1])
                   + ft * ((1 - fp) * self.log_sigma[i1, ip] + fp * self.log_sigma[i1, ip + 1]))
        return 10.0**row.astype(np.float64)


def reference_conditions(temps, log_pressures, chemistry, abundances, species):
    """Partition functions and perturber densities for each table condition."""
    cond_t, cond_q, cond_ne, cond_nh = [], [], [], []
    for t in temps:
        for lp in log_pressures:
            gas = chemistry.solve(float(min(max(t, chemistry.temperatures[0]),
                                            chemistry.temperatures[-1])), 10.0**lp, abundances)
            n = gas.number_densities
            cond_t.append(t)
            cond_q.append(gas.partition_functions[species])
            cond_ne.append(gas.electron_density)
            cond_nh.append(n.get("H", 0.0) + 0.42 * n.get("He", 0.0) + 0.85 * n.get("H2", 0.0))
    return tuple(np.array(x, dtype=float) for x in (cond_t, cond_q, cond_ne, cond_nh))


def species_floor(species, chemistry, abundances, kappa_floor=3e-7):
    """Smallest cross section (cm²) that can raise κ above ``kappa_floor`` cm²/g."""
    import re
    elements = re.findall(r"[A-Z][a-z]?", species.rstrip("+-"))
    eps = min(10.0**(abundances[e] - 12.0) for e in elements)
    # Allow for abundances up to 1 dex above the reference mixture.
    per_gram = 10.0 * eps / (1.4 * 1.6735575e-24)
    return kappa_floor / per_gram


def build_species(lines, species, grid, chemistry, abundances, microturbulence_kms=2.0,
                  kappa_floor=3e-7, wing_cut=0.02):
    """Return (temps, log_pressures, log10 σ table (nT, nP, nλ) float16)."""
    kind = "molecule" if any(c.isupper() for c in species[1:].rstrip("+")) or species in (
        "H2", "C2", "N2", "O2") else "atom"
    temps, log_p = condition_grid(kind)
    cond_t, cond_q, cond_ne, cond_nh = reference_conditions(temps, log_p, chemistry, abundances, species)
    mass = chemistry_mass(chemistry, species)
    floor = species_floor(species, chemistry, abundances, kappa_floor)
    resolution = 1.0 / math.log(grid[1] / grid[0])
    from .linelists import bound_lines
    sel = ((lines["wavelength"] > grid[0] * (1 - wing_cut)) & (lines["wavelength"] < grid[-1] * (1 + wing_cut))
           & bound_lines(lines, species))
    table = build_table(math.log(grid[0]), resolution, len(grid),
                        lines["wavelength"][sel], lines["log_gf"][sel], lines["lower_ev"][sel],
                        lines["gamma_rad"][sel], lines["gamma_stark"][sel], lines["gamma_vdw"][sel],
                        mass, cond_t, cond_q, cond_ne, cond_nh, microturbulence_kms * 1e5,
                        np.full(len(cond_t), floor), wing_cut)
    with np.errstate(divide="ignore"):
        logs = np.log10(np.maximum(table, 1e-38)).astype(np.float16)
    return temps, log_p, logs.reshape(len(temps), len(log_p), len(grid)), floor


def chemistry_mass(chemistry, species):
    import re
    total = 0.0
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", species.rstrip("+-")):
        total += chemistry.atoms[element]["mass_amu"] * (int(count) if count else 1)
    return total
