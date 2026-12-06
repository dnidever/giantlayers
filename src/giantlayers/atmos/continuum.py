"""MARCS-style LTE continuous opacity, vectorized over wavelength.

The cross sections come from the ``jonabs`` absorption tables distributed
with MARCS and Turbospectrum (Gustafsson et al. 2008; Plez 2012).  The
tables are combined with species number densities following the MARCS
``DETABS`` routine, so the continuum depends on the composition only through
the chemical equilibrium supplied by the caller.

Components (numbering follows the table file):

1 H⁻ bf, 2–16 H I bf (n = 1–15), 17 Fe I bf, 18 H I ff, 19 H⁻ ff, 20 H+H,
21 H₂⁺, 22 H₂⁻, 23 He I bf, 24 He I ff, 25 He⁻, 26–27 C I/II bf, 28–29 C I/II
ff, 30 C⁻, 31–32 N I/II bf, 33 N⁻, 34–35 O I/II bf, 36 O⁻, 37 CO⁻, 38 H₂O⁻,
39–46 Mg, Al, Si, Ca I/II bf, 47 Fe II bf, 48 CH, 49 OH, 50 Mg I ff,
51 Si I ff, 52 other neutral-metal ff.  Collision-induced H₂–H₂, H₂–He,
H₂–H and H–He absorption uses the Borysow-group tables.  Scattering is
Thomson plus Rayleigh scattering by H I, He I and H₂.

All wavelengths are vacuum Å and opacities are per gram.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np
from numba import njit, prange

DATA = files("giantlayers.data").joinpath("continuum")
K_B = 1.380649e-16
AVOGADRO = 6.02214076e23
# hc/k in Å K, used for the stimulated emission factor.
HC_K = 1.438776877e8


def _field(text):
    """Parse one Fortran numeric field; blanks are zeros as in a formatted read."""
    field = text.replace(" ", "")
    if not field or field.strip(".E") == "":
        return 0.0
    mantissa, _, exponent = field.upper().partition("E")
    if mantissa in ("", "."):
        return 0.0
    if exponent and exponent[0] not in "+-" and "E" not in field[:-len(exponent)-1]:
        pass
    return float(mantissa) * 10.0**int(exponent) if exponent else float(mantissa)


def _read(stream, count, width=10, per_line=6):
    """Read ``count`` values from fixed-width records of ``per_line`` fields."""
    values = []
    while len(values) < count:
        line = next(stream).rstrip("\r\n").ljust(width * per_line)
        take = min(per_line, count - len(values))
        values.extend(_field(line[i*width:(i+1)*width]) for i in range(take))
    return values


@dataclass
class Component:
    name: str
    log_lambda: bool
    quad_lambda: bool
    extrap_low: bool
    extrap_high: bool
    wavelengths: np.ndarray
    log_t: bool
    quad_t: bool
    extrap_t_low: bool
    extrap_t_high: bool
    use_theta: bool
    temperatures: np.ndarray
    values: np.ndarray  # shape (n_temperature, n_wavelength)


def _flags(line):
    keys = ("ILOGL", "KVADL", "MINEX", "MAXEX", "NLATB", "ILOGT", "KVADT", "MINET",
            "MAXET", "NTETB", "ITETA")
    found = {}
    for token in line.replace("= ", "=").split():
        if "=" in token:
            key, value = token.split("=", 1)
            if key in keys:
                found[key] = int(value)
    return found


@lru_cache(maxsize=1)
def read_jonabs(path=None):
    path = path or DATA.joinpath("jonabs_vac_v07.3.dat")
    with open(path, encoding="latin-1") as stream:
        for line in stream:
            if line.strip().startswith("KOMP="):
                count = int(line.split("KOMP=")[1].split()[0])
                break
        components = []
        for _ in range(count):
            name = next(stream)[:8].strip()
            flags = _flags(next(stream))
            n_lambda = flags["NLATB"]
            wave = np.array(_read(stream, n_lambda, 10))
            tflags = _flags(next(stream))
            n_t = tflags["NTETB"]
            temps = np.array(_read(stream, n_t, 10)) if n_t > 1 else np.zeros(1)
            table = np.array([_read(stream, n_lambda, 10) for _ in range(n_t)])
            components.append(Component(
                name, flags["ILOGL"] > 0, flags["KVADL"] > 0, flags["MINEX"] > 0,
                flags["MAXEX"] > 0, wave, tflags["ILOGT"] > 0, tflags["KVADT"] > 0,
                tflags["MINET"] > 0, tflags["MAXET"] > 0, tflags["ITETA"] > 0, temps, table))
    return components


def _interp_axis(x, grid, values, quadratic, extrap_low, extrap_high, edges=None):
    """Interpolate rows of ``values`` (last axis on ``grid``) to points ``x``.

    Returns the interpolated array and a mask of points set to zero opacity.
    """
    n = len(grid)
    x = np.asarray(x, dtype=float)
    out = np.zeros(values.shape[:-1] + x.shape)
    if n == 1:
        out[...] = values[..., :1]
        return out, np.zeros(x.shape, bool)
    i = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, n - 2)
    zero = np.zeros(x.shape, bool)
    if not extrap_low:
        zero |= x < grid[0]
    if not extrap_high:
        zero |= x >= grid[-1]
    x0, x1 = grid[i], grid[i + 1]
    a = (x - x0) / (x1 - x0)
    linear = values[..., i] * (1 - a) + values[..., i + 1] * a
    out = linear
    if quadratic and n > 2:
        # Three-point Lagrange interpolation, avoiding tabulated discontinuities
        # (pairs of points closer than 2 Å in wavelength).
        j = np.clip(i, 0, n - 3)
        inside = (x >= grid[0]) & (x < grid[-1])
        if edges is not None:
            bad = edges[j] | edges[j + 1] | edges[j + 2]
            # Only a discontinuity between j+1 and j+2 or j and j+1 matters.
            inside &= ~(bad & ((grid[j + 1] - grid[j] < 2.0) | (grid[j + 2] - grid[j + 1] < 2.0)))
        g0, g1, g2 = grid[j], grid[j + 1], grid[j + 2]
        l0 = (x - g1) * (x - g2) / ((g0 - g1) * (g0 - g2))
        l1 = (x - g0) * (x - g2) / ((g1 - g0) * (g1 - g2))
        l2 = (x - g0) * (x - g1) / ((g2 - g0) * (g2 - g1))
        quad = values[..., j] * l0 + values[..., j + 1] * l1 + values[..., j + 2] * l2
        out = np.where(inside, quad, linear)
    return out, zero


# How each DETABS component enters the total (see Continuum.opacity).
_PLAIN, _HYDROGEN, _OVER_STIM, _RYDBERG = 0, 1, 2, 3
_CLASS = np.zeros(53, np.int64)
_CLASS[list(range(2, 17)) + [18]] = _HYDROGEN
_CLASS[[19, 25, 30, 33, 36, 37, 38, 48, 49]] = _OVER_STIM
_CLASS[[24, 28, 29, 50, 51, 52]] = _RYDBERG


@njit(cache=True, parallel=True)
def _continuum_sum(rows, comp_idx, comp_w, comp_nw, log_t, zero, any_zero, fakt, cls,
                   stim, lambda3, lambda3_rydberg):
    """Σ_k fakt_k f_k(λ) c_k(λ; T) over the components in one pass.

    ``rows`` stacks every component's table rows (temperature × λ);
    ``comp_idx``/``comp_w`` are the row indices and interpolation weights of
    each component at the current temperature."""
    ncomp = comp_idx.shape[0]
    nl = rows.shape[1]
    total = np.zeros(nl)
    for m in prange(nl):
        acc = 0.0
        for c in range(ncomp):
            f = fakt[c]
            if f == 0.0 or comp_nw[c] == 0:
                continue
            if any_zero[c] and zero[c, m]:
                continue
            v = 0.0
            for j in range(comp_nw[c]):
                v += comp_w[c, j] * rows[comp_idx[c, j], m]
            if log_t[c]:
                v = math.exp(v)
            v *= f
            k = cls[c]
            if k == 1:
                v *= lambda3[m]
            elif k == 2:
                v /= stim[m]
            elif k == 3:
                v *= lambda3_rydberg[m]
            acc += v
        total[m] = acc
    return total


_BLOCK = 256   # wavelengths per cache block in _continuum_layers


@njit(cache=True, parallel=True)
def _continuum_layers(rows, idx, comp_w, comp_nw, log_t, zero, any_zero, fakt, cls,
                      temps, wavelengths, lambda3, lambda3_rydberg, hrest,
                      cia_rows, cia_lo, cia_hi, cia_qt, cia_weight, rho,
                      scat_e, scat_h, scat_h2, scat_he, rayleigh_h, rayleigh_h2, rayleigh_he,
                      absorption, scattering):
    """Continuum absorption and scattering of many layers in one pass.

    Per layer and wavelength the arithmetic is that of ``_continuum_sum``
    followed by ``Continuum._finish``.  The work is split into wavelength
    blocks, and each block is done for every layer before moving on, so
    the component rows of a block (shared between layers) are read from
    memory once instead of once per layer."""
    n_layer = temps.shape[0]
    nl = wavelengths.shape[0]
    ncomp = fakt.shape[1]
    ncia = cia_lo.shape[1]
    nblock = (nl + _BLOCK - 1) // _BLOCK
    for blk in prange(nblock):
        m0 = blk * _BLOCK
        m1 = min(nl, m0 + _BLOCK)
        for layer in range(n_layer):
            tot = absorption[layer]
            for m in range(m0, m1):
                tot[m] = 0.0
            for c in range(ncomp):
                f = fakt[layer, c]
                nw = comp_nw[layer, c]
                if f == 0.0 or nw == 0:
                    continue
                k = cls[c]
                lt = log_t[c]
                az = any_zero[c]
                r0 = rows[idx[layer, c, 0]]
                r1 = rows[idx[layer, c, 1]]
                r2 = rows[idx[layer, c, 2]]
                w0 = comp_w[layer, c, 0]
                w1 = comp_w[layer, c, 1]
                w2 = comp_w[layer, c, 2]
                zc = zero[c]
                for m in range(m0, m1):
                    if az and zc[m]:
                        continue
                    v = 0.0
                    v += w0 * r0[m]
                    if nw > 1:
                        v += w1 * r1[m]
                    if nw > 2:
                        v += w2 * r2[m]
                    if lt:
                        v = math.exp(v)
                    v *= f
                    if k == 1:
                        v *= lambda3[m]
                    elif k == 2:
                        v /= stim_at(wavelengths[m], temps[layer])
                    elif k == 3:
                        v *= lambda3_rydberg[m]
                    tot[m] += v
            t = temps[layer]
            hr = hrest[layer]
            rh = rho[layer]
            sc = scattering[layer]
            for m in range(m0, m1):
                stim = stim_at(wavelengths[m], t)
                total = tot[m] + hr * lambda3[m]
                for i in range(ncia):
                    wt = cia_weight[layer, i]
                    if wt > 0:
                        qt = cia_qt[layer, i]
                        v = qt * cia_rows[cia_hi[layer, i], m] + (1 - qt) * cia_rows[cia_lo[layer, i], m]
                        val = math.exp(min(v, 700.0)) if v > -70 else 0.0
                        total = total + val * wt / rh / stim
                tot[m] = total * stim
                sc[m] = (scat_e[layer] + rayleigh_h[m] * 2 * scat_h[layer]
                         + rayleigh_h2[m] * scat_h2[layer] + rayleigh_he[m] * scat_he[layer])


@njit(cache=True, inline="always")
def stim_at(wavelength, t):
    return -math.expm1(-HC_K / (wavelength * t))


def _axis_weights(x, grid, quadratic):
    """Weights of the grid points for interpolating at the scalar ``x``,
    identical to ``_interp_axis`` with extrapolation on both sides."""
    n = len(grid)
    i = min(max(int(np.searchsorted(grid, x, side="right")) - 1, 0), n - 2)
    if quadratic and n > 2 and grid[0] <= x < grid[-1]:
        j = min(i, n - 3)
        g0, g1, g2 = grid[j], grid[j + 1], grid[j + 2]
        return ((j, (x - g1) * (x - g2) / ((g0 - g1) * (g0 - g2))),
                (j + 1, (x - g0) * (x - g2) / ((g1 - g0) * (g1 - g2))),
                (j + 2, (x - g0) * (x - g1) / ((g2 - g0) * (g2 - g1))))
    a = (x - grid[i]) / (grid[i + 1] - grid[i])
    return ((i, 1.0 - a), (i + 1, a))


class Continuum:
    """Prepared continuum tables on a fixed wavelength grid."""

    def __init__(self, wavelengths):
        self.wavelengths = np.asarray(wavelengths, dtype=float)
        self.components = read_jonabs()
        self._tables = []
        for comp in self.components:
            grid = comp.wavelengths
            edges = np.zeros(len(grid), bool)
            close = np.diff(grid) < 2.0
            edges[:-1] |= close
            edges[1:] |= close
            values = comp.values
            if comp.log_lambda:
                values = np.log(np.where(values > 0, values, 1e-37))
            row, zero = _interp_axis(self.wavelengths, grid, values, comp.quad_lambda,
                                     comp.extrap_low, comp.extrap_high, edges)
            if comp.log_lambda and not comp.log_t:
                row = np.exp(row)
            elif comp.log_t and not comp.log_lambda:
                row = np.log(np.where(row > 0, row, 1e-37))
            self._tables.append((np.ascontiguousarray(row), zero))
        self._any_zero = [bool(z.any()) for _, z in self._tables]
        # Stacked form for the compiled sum (component k is index k − 1).
        self._row_start = np.cumsum([0] + [r.shape[0] for r, _ in self._tables])[:-1]
        self._rows = np.ascontiguousarray(np.concatenate([r for r, _ in self._tables]))
        self._zero = np.array([z for _, z in self._tables])
        self._any_zero_np = np.array(self._any_zero)
        self._log_t = np.array([c.log_t for c in self.components])
        self._cls = _CLASS[1:len(self.components) + 1].copy()
        self._weight_cache = {}
        self._tables = [(self._rows[a:a + r.shape[0]], z)
                        for a, (r, z) in zip(self._row_start, self._tables)]
        self.cia = [_read_cia(name) for name in
                    ("CIA.H2-H2.Yi.dat", "CIA.H2-He.dat", "CIA.H2-H.dat", "CIA.H-He.dat")]
        self.wavenumber = 1e8 / self.wavelengths
        self._cia_rows = []
        for c in self.cia:
            temps, rows = _cia_on_grid(c, self.wavenumber)
            self._cia_rows.append((temps, (np.log(np.where(rows > 0, rows, 1e-300)),)))
        lam = self.wavelengths
        xray = np.maximum(lam, 1026.0)
        x2 = 1 / xray**2
        self.rayleigh_h = np.where(lam >= 1400, x2*x2*(5.799e-13 + x2*(1.422e-6 + x2*2.784)), 0.0)
        self.rayleigh_h2 = x2*x2*(8.14e-13 + x2*(1.28e-6 + x2*1.61))
        self.rayleigh_he = 0.66520e-24*4.0*(500.0/lam)**4
        self.lambda3 = lam**3
        self.lambda3_rydberg = (lam / 911.27)**3

    def component(self, index, temperature):
        """Tabulated value of component ``index`` (1-based) at one temperature."""
        comp = self.components[index - 1]
        row, zero = self._tables[index - 1]
        if row.shape[0] == 1:
            value = row[0]
        else:
            x = 5040.0 / temperature if comp.use_theta else temperature
            grid = comp.temperatures
            if (x < grid[0] and not comp.extrap_t_low) or (x > grid[-1] and not comp.extrap_t_high):
                return np.zeros_like(self.wavelengths)
            value = None
            for k, w in _axis_weights(x, grid, comp.quad_t):
                value = w * row[k] if value is None else value + w * row[k]
        if comp.log_t:
            value = np.exp(value)
        if self._any_zero[index - 1]:
            value = np.where(zero, 0.0, value)
        return value

    def _coefficients(self, temperature, electron_density, density, n, q):
        """DETABS factors of the tabulated components for one layer."""
        t = temperature
        theta = 5040.0 / t
        kt = K_B * t
        pe = electron_density * kt
        rho = density
        get = lambda name: n.get(name, 0.0)
        fakt = np.zeros(53)
        fakt[1] = 1e-18 * get("H-") / rho
        fakt[19] = pe * get("H") * 1e-26 / rho
        # Hydrogen bound-free levels and the hydrogenic ff, following DETABS.
        dxi = 4.98e-4 * theta * np.sqrt(max(pe, 1e-30))
        levels = np.sqrt(13.595) / np.sqrt(dxi)
        teta31 = 31.30364 * theta
        xfakh = 2.0898e-26 * get("H") / (rho * q.get("H", 2.0))
        nniv = int(min(15, levels))
        for m in range(1, nniv + 1):
            fakt[m + 1] = xfakh * np.exp(-teta31 * (1 - 1 / m**2)) / m**3
        if nniv >= 1:
            fakt[nniv + 1] *= min(levels - nniv, 1.0)
        umc = 2.302585 * dxi * theta
        expj = xfakh * np.exp(-teta31 + umc) / (2 * teta31)
        addf = np.exp(teta31 / (nniv + 0.5)**2 - umc) - 1 if levels >= 15.5 else 0.0
        fakt[18] = expj
        hrest = expj * addf
        fakt[20] = 1e-50 * get("H")**2 / rho
        fakt[21] = 1e-40 * get("H") * get("H+") / rho
        fakt[22] = pe * get("H2") / rho
        fakt[23] = get("He") / (rho * q.get("He", 1.0))
        fakt[24] = 1e-40 * electron_density * get("He+") / rho
        fakt[25] = 1e-26 * pe * get("He") / rho
        fakt[26] = get("C") / (rho * q.get("C", 1.0))
        fakt[27] = get("C+") / (rho * q.get("C+", 1.0))
        fakt[28] = 1e-40 * electron_density * get("C+") / rho
        fakt[29] = 1e-40 * electron_density * get("C++") / rho
        fakt[30] = 1e-27 * pe * get("C") / rho
        fakt[31] = get("N") / (rho * q.get("N", 1.0))
        fakt[32] = get("N+") / (rho * q.get("N+", 1.0))
        fakt[33] = 1e-27 * pe * get("N") / rho
        fakt[34] = get("O") / (rho * q.get("O", 1.0))
        fakt[35] = get("O+") / (rho * q.get("O+", 1.0))
        fakt[36] = 1e-26 * pe * get("O") / rho
        fakt[37] = 1e-26 * pe * get("CO") / rho
        fakt[38] = 1e-26 * pe * get("H2O") / rho
        for index, element in ((39, "Mg"), (41, "Al"), (43, "Si"), (45, "Ca")):
            fakt[index] = get(element) / (rho * q.get(element, 1.0))
            fakt[index + 1] = get(element + "+") / (rho * q.get(element + "+", 1.0))
        fakt[17] = get("Fe") / (rho * q.get("Fe", 1.0))
        fakt[47] = get("Fe+") / (rho * q.get("Fe+", 1.0))
        fakt[48] = get("CH") * 13.02 / (AVOGADRO * rho)
        fakt[49] = get("OH") * 17.01 / (AVOGADRO * rho)
        fakt[50] = 1e-40 * electron_density * get("Mg+") / rho
        fakt[51] = 1e-40 * electron_density * get("Si+") / rho
        # DETABS sums all first ions except H, He, C, Mg and Si (elements 1, 2, 6, 12, 14).
        species = tuple(n)
        keys = self.__dict__.get("_other_ions")
        if keys is None or keys[0] != species:
            keys = self._other_ions = (species, [k for k in n if k.endswith("+") and k.count("+") == 1
                                                 and k not in ("H+", "He+", "C+", "Mg+", "Si+")])
        other = sum(n[k] for k in keys[1])
        fakt[52] = 1e-40 * electron_density * other / rho

        return fakt, hrest, kt, pe, rho, get

    def _cia_pairs(self, t, kt, get):
        """Products of partial pressures (amagat²) of the CIA pairs, as in DETABS."""
        amagat = lambda name: get(name) * kt * 273.0 / t * 0.987e-6
        amagat2 = lambda name: get(name) * kt / t * 2.6945e-4
        return (amagat("H2")**2, amagat("He") * amagat("H2"),
                amagat2("H") * amagat2("H2"), amagat2("H") * amagat2("He"))

    def opacity(self, temperature, electron_density, density, n, q):
        """Return (absorption, scattering) in cm²/g.

        ``n`` maps species names (``"H"``, ``"H+"``, ``"H-"``, ``"H2"``, ``"Fe"``,
        ``"Fe+"``, ``"CO"``...) to number densities in cm⁻³ and ``q`` maps the
        same names to partition functions.
        """
        t = temperature
        fakt, hrest, kt, pe, rho, get = self._coefficients(temperature, electron_density, density, n, q)
        stim = -np.expm1(-HC_K / (self.wavelengths * t))
        ncomp = len(self.components)
        idx, w, nw = self._cached_weights(t, fakt)
        total = _continuum_sum(self._rows, idx, w, nw, self._log_t, self._zero, self._any_zero_np,
                               np.ascontiguousarray(fakt[1:ncomp + 1]), self._cls, stim,
                               self.lambda3, self.lambda3_rydberg)
        total = total + hrest * self.lambda3
        return self._finish(total, stim, t, kt, pe, rho, get, q)

    def _cached_weights(self, t, fakt):
        cached = self._weight_cache.get(t)
        if cached is not None and np.array_equal(cached[0], fakt != 0.0):
            return cached[1:]
        idx, w, nw = self._weights(t, fakt)
        if len(self._weight_cache) > 2048:
            self._weight_cache.clear()
        self._weight_cache[t] = (fakt != 0.0, idx, w, nw)
        return idx, w, nw

    def opacity_layers(self, temperatures, gases):
        """(absorption, scattering) arrays (n_layers, nλ) in cm²/g for many layers.

        ``gases`` are the chemical-equilibrium states of the layers (with
        electron_density, mass_density, number_densities and
        partition_functions).  Equivalent to calling ``opacity`` per layer,
        in one compiled pass over the tables."""
        temperatures = np.asarray(temperatures, float)
        n_layer = len(temperatures)
        ncomp = len(self.components)
        nl = len(self.wavelengths)
        fakts = np.zeros((n_layer, ncomp))
        idx = np.zeros((n_layer, ncomp, 3), np.int64)
        cw = np.zeros((n_layer, ncomp, 3))
        nw = np.zeros((n_layer, ncomp), np.int64)
        hrest = np.zeros(n_layer)
        rho = np.zeros(n_layer)
        ncia = len(self._cia_rows)
        cia_lo = np.zeros((n_layer, ncia), np.int64)
        cia_hi = np.zeros((n_layer, ncia), np.int64)
        cia_qt = np.zeros((n_layer, ncia))
        cia_w = np.zeros((n_layer, ncia))
        scat = np.zeros((4, n_layer))
        if not hasattr(self, "_cia_stack"):
            self._cia_start = np.cumsum([0] + [r[0].shape[0] for _, r in self._cia_rows])[:-1]
            self._cia_stack = np.ascontiguousarray(np.concatenate([r[0] for _, r in self._cia_rows]))
        for k, (t, gas) in enumerate(zip(temperatures, gases)):
            n, q = gas.number_densities, gas.partition_functions
            fakt, hr, kt, pe, rh, get = self._coefficients(t, gas.electron_density,
                                                          gas.mass_density, n, q)
            fakts[k] = fakt[1:ncomp + 1]
            idx[k], cw[k], nw[k] = self._cached_weights(t, fakt)
            hrest[k] = hr
            rho[k] = rh
            for i, ((temps, _), weight) in enumerate(zip(self._cia_rows, self._cia_pairs(t, kt, get))):
                it = int(np.clip(np.searchsorted(temps, t, side="right") - 1, 0, len(temps) - 2))
                cia_lo[k, i] = self._cia_start[i] + it
                cia_hi[k, i] = self._cia_start[i] + it + 1
                cia_qt[k, i] = (t - temps[it]) / (temps[it + 1] - temps[it])
                cia_w[k, i] = weight
            scat[0, k] = 4.8206e-9 * pe / (t * rh)
            scat[1, k] = get("H") / (rh * q.get("H", 2.0))
            scat[2, k] = get("H2") / rh
            scat[3, k] = get("He") / rh
        layer_args = (idx, cw, nw, fakts, temperatures, hrest, cia_lo, cia_hi, cia_qt, cia_w, rho,
                      scat[0], scat[1], scat[2], scat[3])
        gpu = self.__dict__.get("gpu")
        if gpu is not None and gpu.worth(n_layer, nl):
            return gpu.continuum(self, *layer_args)
        absorption = np.empty((n_layer, nl))
        scattering = np.empty((n_layer, nl))
        _continuum_layers(self._rows, idx, cw, nw, self._log_t, self._zero, self._any_zero_np,
                          fakts, self._cls, temperatures, self.wavelengths, self.lambda3,
                          self.lambda3_rydberg, hrest, self._cia_stack, cia_lo, cia_hi, cia_qt,
                          cia_w, rho, scat[0], scat[1], scat[2], scat[3], self.rayleigh_h,
                          self.rayleigh_h2, self.rayleigh_he, absorption, scattering)
        return absorption, scattering

    def _weights(self, t, fakt):
        ncomp = len(self.components)
        idx = np.zeros((ncomp, 3), np.int64)
        w = np.zeros((ncomp, 3))
        nw = np.zeros(ncomp, np.int64)
        for c, comp in enumerate(self.components):
            if fakt[c + 1] == 0.0:
                continue
            start = self._row_start[c]
            if self._tables[c][0].shape[0] == 1:
                pairs = ((0, 1.0),)
            else:
                x = 5040.0 / t if comp.use_theta else t
                grid = comp.temperatures
                if (x < grid[0] and not comp.extrap_t_low) or (x > grid[-1] and not comp.extrap_t_high):
                    continue
                pairs = _axis_weights(x, grid, comp.quad_t)
            for j, (k, wk) in enumerate(pairs):
                idx[c, j] = start + k
                w[c, j] = wk
            nw[c] = len(pairs)
        return idx, w, nw

    def _finish(self, total, stim, t, kt, pe, rho, get, q):
        # Collision-induced absorption.  The Borysow tables are in cm⁻¹ amagat⁻²;
        # convert partial pressures (dyn cm⁻²) to amagat as in DETABS.
        pairs = self._cia_pairs(t, kt, get)
        for (temps, rows), weight in zip(self._cia_rows, pairs):
            if weight > 0:
                total = total + _cia_at(temps, rows, t) * weight / rho / stim
        absorption = total * stim
        scattering = (4.8206e-9 * pe / (t * rho)
                      + self.rayleigh_h * 2 * get("H") / (rho * q.get("H", 2.0))
                      + self.rayleigh_h2 * get("H2") / rho
                      + self.rayleigh_he * get("He") / rho)
        return absorption, scattering


def _read_cia(name):
    with open(DATA.joinpath(name), encoding="latin-1") as stream:
        stream.readline()
        nwave = int(stream.readline().split()[0])
        ntemp = int(stream.readline().split()[0])
        temps = np.array([float(x) for x in stream.readline().split()[:ntemp]])
        stream.readline()
        line = stream.readline()
        if not line.lstrip().startswith("="):
            raise ValueError(f"Unexpected CIA header in {name}")
        rows = [list(map(float, stream.readline().split()[:ntemp + 1])) for _ in range(nwave)]
    rows = np.array(rows)
    order = np.argsort(rows[:, 0])
    return temps, rows[order, 0], rows[order, 1:]


def _cia_on_grid(cia, wavenumber):
    temps, wave, values = cia
    out = np.empty((len(temps), len(wavenumber)))
    for j in range(len(temps)):
        out[j] = np.interp(wavenumber, wave, values[:, j], left=values[0, j], right=0.0)
    out[:, wavenumber > wave[-1]] = 0.0
    return temps, out


def _cia_at(temps, rows, t):
    """Log-linear interpolation in T; ``rows`` may be given as log values
    (a ``(temps, log_rows, True)`` tuple from ``Continuum``)."""
    it = int(np.clip(np.searchsorted(temps, t, side="right") - 1, 0, len(temps) - 2))
    qt = (t - temps[it]) / (temps[it + 1] - temps[it])
    if isinstance(rows, tuple):
        lo, hi = rows[0][it], rows[0][it + 1]
    else:
        with np.errstate(divide="ignore"):
            lo = np.log(np.where(rows[it] > 0, rows[it], 1e-300))
            hi = np.log(np.where(rows[it + 1] > 0, rows[it + 1], 1e-300))
    return _cia_exp(qt, lo, hi)


@njit(cache=True)
def _cia_exp(qt, lo, hi):
    out = np.empty(lo.shape[0])
    for m in range(lo.shape[0]):
        v = qt * hi[m] + (1 - qt) * lo[m]
        out[m] = math.exp(min(v, 700.0)) if v > -70 else 0.0
    return out
