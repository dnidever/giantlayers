"""Neural-network emulator of complete model atmospheres (full-atmosphere emulator v1).

A fully connected network maps (T_eff, log g, [M/H], [α/M], [C/M]) to every
depth-dependent column of a MARCS-format model on the standard 56-point
lgTauR mesh (−5 to +2): lgTau5, Depth, T, Pe, Pg, Prad, Pturb, KappaRoss,
Density, Mu, Vconv, Fconv/F, RHOX, lgPgas and the 32 logarithmic partial
pressures.  It uses the same inputs as the start-guess emulator
(:func:`giantlayers.atmos.emulator.features`), including the source flag
(1 = GiantLayers, 0 = MARCS).  It was trained by ``tools/train_full.py`` on
the 134,780 converged 1 M☉ GiantLayers models of grid v1 (the cool core and
the HGE extension; the 85 cool-core points that converged only at a higher
mass are left out) and 383,701 MARCS models, and is saved as an ``.npz`` of
plain arrays, so evaluating it needs only numpy.

Version 1 adds a second network of the same layout trained only on models
with T_eff ≤ 3800 K (``atmos_full_emulator_cool.npz``).  Below 3400 K the
cool network is used; above 3700 K the main network; in between, their
outputs are blended linearly in T_eff.  On held-out cool-core models this
lowers the median RMS temperature error over log τ_R −4…0 below 3300 K from
6.4 K (main network of v0) to 4.0 K, and the SynSpec normalized-flux RMS in
the APOGEE band for 2900–3200 K from 0.0029 to 0.0014 (median) and from
0.0205 to 0.0043 (worst of 41).  Pass ``cool_path=False`` for the main
network alone.

:meth:`FullEmulator.write_mod` writes a complete ``.mod`` file in the layout
GiantLayers writes.  Header values that follow from the inputs are computed
rather than predicted: the radius at τ_R = 1 is √(G M / g) for M = 1 M☉,
the flux is σ T_eff⁴, the luminosity 4π R² σ T_eff⁴, and the abundances are
a reference mixture scaled by [M/H] and [α/M] (carbon set as ref C + [M/H] +
[C/M]), as ``giantlayers-atmos model`` does.  Pturb is 0, as GiantLayers
writes it.

Limits:

* The result is an interpolation, **not a converged model**.  On held-out
  GiantLayers models the temperature is typically within 2–5 K above
  log τ_R = +1 and about 9 K deeper; pressures and densities within
  0.004–0.01 dex; the equation of state, hydrostatic equilibrium and
  dτ/dm = κ hold to about 0.2 %, 2 % and 2 % (median).
* Valid range: T_eff 2800–5500 K, log g −0.5 to 3, [M/H] −2.5 to +1,
  [α/M] and [C/M] −1 to +1.  GiantLayers-like output only inside the
  footprint of the GiantLayers training models (``gl_mask``: the cool core
  and the HGE staircase); outside it the default is MARCS-like.
* Spherical models of 1 M☉ only (microturbulence 2 km/s, the GiantLayers
  convection parameters).
* The deepest layer (lgTauR = +2) and molecules close to the "absent" floor
  (−99) in hot deep layers are the least reliable values.
"""

import math
from pathlib import Path

import numpy as np

from .emulator import features, in_footprint

SIGMA = 5.670374419e-5     # erg cm⁻² s⁻¹ K⁻⁴
L_SUN = 3.828e33           # erg s⁻¹
G_GRAV = 6.674e-8          # cm³ g⁻¹ s⁻²
M_SUN = 1.989e33           # g
ALPHA_ELEMENTS = {"O", "Ne", "Mg", "Si", "S", "Ar", "Ca", "Ti"}
STRUCTURE = ["lgTau5", "Depth", "T", "Pe", "Pg", "Prad", "Pturb"]
THERMODYNAMICS = ["KappaRoss", "Density", "Mu", "Vconv", "Fconv/F", "RHOX"]
LOG_COLUMNS = {"Pe", "Pg", "Prad", "KappaRoss", "Density", "RHOX"}
_LINEAR = {"lgTau5", "Mu", "Fconv/F", "Pturb", "T", "Depth", "Vconv"}
PACKAGED = "atmos_full_emulator.npz"
PACKAGED_COOL = "atmos_full_emulator_cool.npz"
BLEND = (3400.0, 3700.0)   # T_eff range over which the cool network hands over to the main one


def forward(column, y, teff, logg):
    """Network target for a column of a model (the transform used in training)."""
    if column == "T":
        return y / teff
    if column == "Depth":
        return y * 10 ** logg / 1e12
    if column in LOG_COLUMNS:
        return np.log10(np.maximum(y, 1e-300))
    if column == "Vconv":
        return y / 1e5
    if column not in _LINEAR:          # log partial pressures: −99 (absent) floored at −40
        return np.maximum(y, -40.0)
    return y


def inverse(column, y, teff, logg):
    """Physical values of a column from network outputs."""
    if column == "T":
        return y * teff
    if column == "Depth":
        return y * 1e12 / 10 ** logg
    if column in LOG_COLUMNS:
        return 10 ** y
    if column == "Vconv":
        return np.maximum(y, 0.0) * 1e5
    if column == "Fconv/F":
        return np.clip(y, 0.0, None)
    if column not in _LINEAR:
        return np.where(y < -39.0, -99.0, y)
    return y


def default_path(name=PACKAGED):
    """The packaged network, or None if the package has none."""
    from importlib.resources import files
    packaged = files("giantlayers.data") / name
    return str(packaged) if packaged.is_file() else None


def load(path=None):
    return FullEmulator(path)


def _silu(x):
    return x / (1.0 + np.exp(-x))


class _Network:
    def __init__(self, path):
        d = np.load(path)
        if "emulator_full" not in d.files:
            raise ValueError(f"{path} is not a full-atmosphere emulator file")
        n = int(d["n_layers"])
        self.weights = [d[f"W{i}"].astype(float) for i in range(n)]
        self.biases = [d[f"b{i}"].astype(float) for i in range(n)]
        self.y_mean = d["y_mean"].astype(float)
        self.y_std = d["y_std"].astype(float)
        self.out_columns = [str(c) for c in d["out_cols"]]
        self.log_tau = d["log_tau"].astype(float)

    def __call__(self, x):
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < len(self.weights) - 1:
                x = _silu(x)
        return x * self.y_std + self.y_mean


class FullEmulator:
    """Evaluate a network saved by ``tools/train_full.py`` (default: the packaged one).

    ``cool_path``: a network for T_eff ≤ 3800 K blended in below 3700 K (see the
    module notes).  Default: the packaged one when ``path`` is also the default,
    none otherwise; ``False`` for none.
    """

    def __init__(self, path=None, cool_path=None):
        if cool_path is None and path is None:
            cool_path = default_path(PACKAGED_COOL)
        path = path or default_path()
        if path is None:
            raise FileNotFoundError(f"no {PACKAGED} in giantlayers.data; pass a path")
        self.network = _Network(path)
        self.cool = _Network(cool_path) if cool_path else None
        if self.cool is not None and (self.cool.out_columns != self.network.out_columns
                                      or not np.array_equal(self.cool.log_tau, self.network.log_tau)):
            raise ValueError(f"{cool_path} does not match the outputs of {path}")
        d = np.load(path)
        self.weights, self.biases = self.network.weights, self.network.biases
        self.y_mean = d["y_mean"].astype(float)
        self.y_std = d["y_std"].astype(float)
        self.log_tau = d["log_tau"].astype(float)
        self.columns = [str(c) for c in d["columns"]]
        self.out_columns = [str(c) for c in d["out_cols"]]     # fitted columns, then "logR"
        self.constant = {str(c): float(v) for c, v in zip(d["const_cols"], d["const_vals"])}
        self.gl_mask = d["gl_mask"].astype(float) if "gl_mask" in d.files else None

    def source_for(self, teff, logg):
        """1 (GiantLayers) inside the footprint of the GiantLayers training models, else 0 (MARCS)."""
        if self.gl_mask is None:
            return 1.0
        return 1.0 if in_footprint(self.gl_mask, teff, logg) else 0.0

    def raw(self, params, source=None, plane_parallel=0.0):
        """Network outputs (transformed, see :func:`forward`) for an (n, 5) parameter array."""
        p = np.atleast_2d(np.asarray(params, dtype=float))
        if source is None:
            source = np.array([self.source_for(t, g) for t, g in p[:, :2]])
        x = features(p, source, plane_parallel)
        y = self.network(x)
        if self.cool is not None:
            w = np.clip((BLEND[1] - p[:, 0]) / (BLEND[1] - BLEND[0]), 0.0, 1.0)
            k = w > 0
            if k.any():
                y[k] = w[k, None] * self.cool(x[k]) + (1 - w[k, None]) * y[k]
        return y

    def predict(self, params, source=None, plane_parallel=0.0):
        """Physical model columns for an (n, 5) array of (Teff, log g, [M/H], [α/M], [C/M]).

        Returns a dict: each ``.mod`` column name -> (n, 56) array on ``self.log_tau``,
        and 'Radius' -> (n,) radius at τ_R = 1 for 1 M☉ (√(G M / g)).  ``source``:
        None picks GiantLayers inside the footprint and MARCS outside; 1.0 or 0.0 forces one.
        """
        p = np.atleast_2d(np.asarray(params, dtype=float))
        y = self.raw(p, source, plane_parallel)
        nd = len(self.log_tau)
        teff, logg = p[:, :1], p[:, 1:2]
        out = {}
        for j, c in enumerate(self.out_columns[:-1]):
            out[c] = inverse(c, y[:, j * nd:(j + 1) * nd], teff, logg)
        for c, v in self.constant.items():
            out[c] = inverse(c, np.full((len(p), nd), v), teff, logg)
        out["Radius"] = np.sqrt(G_GRAV * M_SUN / 10 ** p[:, 1])
        return out

    def write_mod(self, params, path, ref_mod, carbon_set=None, source=None):
        """Write a complete MARCS-format ``.mod`` for one parameter set.

        ``ref_mod``: the reference (solar) MARCS model whose abundances are scaled,
        as ``--abundances`` of ``giantlayers-atmos model``.  ``carbon_set``: log ε(C)
        as ``--set C=…``; default ref C + [M/H] + [C/M].
        """
        from ..lte_chemistry import Thermochemistry
        from ..marcs_writer import MarcsDocument, read_document, write_document
        teff, logg, mh, am, cm = [float(v) for v in params]
        q = {k: v[0] for k, v in self.predict([[teff, logg, mh, am, cm]], source).items()}
        ref = read_document(ref_mod)
        atoms = Thermochemistry().atoms
        name_of = {d["atomic_number"]: e for e, d in atoms.items()}
        ab = list(ref.abundances)
        for z in range(3, 93):
            e = name_of.get(z)
            if e is None or ab[z - 1] <= -99.0:
                continue
            ab[z - 1] += mh + (am if e in ALPHA_ELEMENTS else 0.0)
        ab[5] = carbon_set if carbon_set is not None else ref.abundances[5] + mh + cm
        ab = [max(round(v, 2), -99.99) for v in ab]
        ab[0] = 12.0
        mass = {d["atomic_number"]: d["mass_amu"] for d in atoms.values()}
        total = sum(10 ** (ab[z - 1] - 12) * m for z, m in mass.items() if z <= 92 and ab[z - 1] > -99)
        x = mass[1] / total
        y = 10 ** (ab[1] - 12) * mass[2] / total
        radius = q["Radius"]
        lum = 4 * math.pi * radius**2 * SIGMA * teff**4 / L_SUN
        header = (
            f"s{teff:.0f}_g{logg:+.1f}_m1.0_t02_giantlayers-emulated_z{mh:+.2f}_a{am:+.2f}",
            f"  {teff:.0f}.      Teff [K] GiantLayers full-atmosphere emulator v1 (not a converged model)",
            f"  {SIGMA * teff**4:.4E} Flux [erg/cm2/s]",
            f"  {10**logg:.4E} Surface gravity [cm/s2]",
            "  2.0        Microturbulence parameter [km/s]",
            "  1.0        Mass [Msun]",
            f" {mh:+.2f} {am:+.2f} Metallicity [Fe/H] and [alpha/Fe]",
            f"  {radius:.4E} Radius [cm] at Tau(Rosseland)=1.0",
            f"  {lum:10.5f} Luminosity [Lsun]",
            "  1.50 8.00 0.076 0.00 are the convection parameters: alpha, nu, y and beta",
            "  {:.5f} {:.5f} {:.2E} are X, Y and Z, 12C/13C=89 (=solar)".format(x, y, 1 - x - y),
        )
        lt = self.log_tau
        n = len(lt)
        pp = [c for c in self.columns if c not in STRUCTURE + THERMODYNAMICS]
        structure = tuple((lt[k],) + tuple(q[c][k] for c in STRUCTURE) for k in range(n))
        thermo = tuple((lt[k],) + tuple(q[c][k] for c in THERMODYNAMICS) for k in range(n))
        blocks = tuple(tuple(tuple(q[c][k] for c in cols) for k in range(n))
                       for cols in (pp[:11], pp[11:22], pp[22:33]))
        write_document(MarcsDocument(header, tuple(ab), structure, thermo, blocks), Path(path))


def is_full_emulator(path):
    try:
        with np.load(path) as d:
            return "emulator_full" in d.files
    except Exception:
        return False
