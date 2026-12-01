"""Write a converged :class:`~giantlayers.atmos.model.Atmosphere` as a MARCS .mod file."""

import math

import numpy as np

from ..marcs_writer import MarcsDocument, write_document
from .model import G_GRAV, M_SUN, SIGMA

K_B = 1.380649e-16
AMU = 1.66053906660e-24
L_SUN = 3.828e33

_PP_SPECIES = (
    ("H", "H-", "H2", "H2+", "H2O", "OH", "CH", "CO", "CN", "C2"),
    ("N2", "O2", "NO", "NH", "TiO", "C2H2", "HCN", "C2H", "HS", "SiH", "C3H"),
    ("C3", "CS", "SiC", "SiC2", "NS", "SiN", "SiO", "SO", "S2", "SiS", "Other"),
)


def _log_pressure(n, temperature):
    return math.log10(n * K_B * temperature) if n > 0 else -99.0


def to_document(atm, name=None, metallicity=0.0, alpha=0.0, abundances_92=None):
    """Build a :class:`MarcsDocument` from a converged atmosphere."""
    s = atm.s
    st = atm.structure()
    rt = atm.rt
    n = len(atm.T)
    gases = rt["res"]["gases"]
    # τ5000 and column mass on the model depth scale
    dz = np.diff(atm.depth)
    chi5 = rt["chi5000"]
    tau5 = np.empty(n)
    tau5[0] = atm.tau[0] * chi5[0] / (rt["kr"][0] * rt["rho"][0])
    tau5[1:] = tau5[0] + np.cumsum(0.5 * (chi5[1:] + chi5[:-1]) * dz)
    rhox = np.empty(n)
    rhox[0] = atm.Pg[0] / atm.local_gravity()[0]
    rhox[1:] = rhox[0] + np.cumsum(0.5 * (rt["rho"][1:] + rt["rho"][:-1]) * dz)
    mu = rt["rho"] * K_B * atm.T / (atm.Pg * AMU)
    v_if = atm.conv["v"]
    vconv = np.concatenate([[v_if[0]], 0.5 * (v_if[1:] + v_if[:-1]), [v_if[-1]]])
    fconv = st["fconv"]
    fc_layer = np.concatenate([[fconv[0]], 0.5 * (fconv[1:-1] + fconv[:-2]), [fconv[-2]]])

    structure = tuple((atm.log_tau[k], math.log10(max(tau5[k], 1e-99)), atm.depth[k], atm.T[k],
                       st["Pe"][k], atm.Pg[k], atm.prad[k], 0.0) for k in range(n))
    thermo = tuple((atm.log_tau[k], rt["kr"][k], rt["rho"][k], mu[k], vconv[k],
                    max(fc_layer[k], 0.0), rhox[k]) for k in range(n))
    pp = []
    for block, species in enumerate(_PP_SPECIES):
        rows = []
        for k in range(n):
            nd = gases[k].number_densities
            vals = [_log_pressure(nd.get(sp, 0.0), atm.T[k]) for sp in species]
            if block == 0:
                vals = [math.log10(atm.Pg[k])] + vals
            rows.append(tuple(vals))
        pp.append(tuple(rows))

    radius = atm.radius_ref if s.spherical else 1.0
    lum = (4 * math.pi * radius**2 * SIGMA * s.teff**4 / L_SUN) if s.spherical else 1.0
    geometry = "s" if s.spherical else "p"
    if name is None:
        name = (f"{geometry}{s.teff:.0f}_g{s.logg:+.1f}_m{s.mass if s.spherical else 0.0:.1f}"
                f"_t{s.vmic:02.0f}_giantlayers_z{metallicity:+.2f}_a{alpha:+.2f}")
    header = (
        name,
        f"  {s.teff:.0f}.      Teff [K] GiantLayers opacity-sampling model",
        f"  {SIGMA * s.teff**4:.4E} Flux [erg/cm2/s]",
        f"  {10**s.logg:.4E} Surface gravity [cm/s2]",
        f"  {s.vmic:.1f}        Microturbulence parameter [km/s]",
        f"  {s.mass if s.spherical else 0.0:.1f}        Mass [Msun]",
        f" {metallicity:+.2f} {alpha:+.2f} Metallicity [Fe/H] and [alpha/Fe]",
        f"  {radius:.4E} Radius [cm] at Tau(Rosseland)=1.0",
        f"  {lum:10.5f} Luminosity [Lsun]",
        f"  {s.alpha:.2f} {s.nu:.2f} {s.y:.3f} 0.00 are the convection parameters: alpha, nu, y and beta",
        "  {:.5f} {:.5f} {:.2E} are X, Y and Z, 12C/13C=89 (=solar)".format(*_mass_fractions(atm)),
    )
    if abundances_92 is None:
        abundances_92 = _abundance_vector(atm)
    return MarcsDocument(header, tuple(abundances_92), structure, thermo, tuple(pp))


def _mass_fractions(atm):
    m = {e: 10**(atm.abundances[e] - 12) * d["mass_amu"]
         for e, d in atm.chem.atoms.items() if e in atm.abundances}
    total = sum(m.values())
    x = m.get("H", 0.0) / total
    y = m.get("He", 0.0) / total
    return x, y, 1 - x - y


def _abundance_vector(atm):
    vec = [-99.0] * 92
    for element, data in atm.chem.atoms.items():
        z = data["atomic_number"]
        if z <= 92 and element in atm.abundances:
            # the fixed-width 7.2f columns hold values down to −99.99
            vec[z - 1] = max(round(float(atm.abundances[element]), 2), -99.99)
    vec[0] = 12.0
    return vec


def write_marcs(atm, path, **kwargs):
    write_document(to_document(atm, **kwargs), path)
