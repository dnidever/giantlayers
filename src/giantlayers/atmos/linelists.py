"""Read Synspec-format atomic and molecular line lists into numpy arrays.

Supported files are the Synspec ``.19`` (atoms) and ``.20`` (molecules)
lists distributed with synple (e.g. ``gfATO.19``, ``gfMOLsun.20``,
``gfTiO.20``, ``H2O-8.20``).  Wavelengths are in nm, in air above 200 nm,
and are converted here to vacuum Å.  Species codes are ``Z.ion`` for atoms
(``26.01`` is Fe II) and concatenated two-digit atomic numbers for
molecules (``607`` is CN, ``10108`` is H₂O).
"""

import gzip
from pathlib import Path

import numpy as np

ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
            "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
            "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
            "Fr Ra Ac Th Pa U").split()
CM_TO_EV = 1.23984198e-4

# Synspec molecular codes and the matching chemistry species names.
MOLECULES = {
    101: "H2", 106: "CH", 107: "NH", 108: "OH", 112: "MgH", 114: "SiH", 120: "CaH",
    126: "FeH", 606: "C2", 607: "CN", 608: "CO", 814: "SiO", 822: "TiO", 823: "VO",
    840: "ZrO", 10108: "H2O", 111: "NaH", 813: "AlO", 820: "CaO", 124: "CrH", 812: "MgO",
    707: "N2", 808: "O2", 708: "NO", 616: "CS", 816: "SO", 10106: "HCN", 60106: "C2H2",
}


def air_to_vacuum(air):
    """Convert air wavelengths in Å to vacuum (Morton 2000 / VALD formula)."""
    air = np.asarray(air, dtype=float)
    s2 = (1e4 / air)**2
    n = 1 + 0.0000834254 + 0.02406147 / (130 - s2) + 0.00015998 / (38.9 - s2)
    return np.where(air > 2000.0, air * n, air)


def atomic_species(code):
    z = int(code)
    ion = int(round((code - z) * 100))
    name = ELEMENTS[z - 1]
    return name + "+" * ion


def _open(path):
    path = Path(path)
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


# Lists whose wavelengths are already in vacuum (HITRAN/ExoMol based).
VACUUM_LISTS = ("H2O", "TiO")


def read_synspec(path, molecular=None, vacuum=None):
    """Return a dict of arrays: wavelength (vacuum Å), species, log_gf,
    lower energy (eV), and log10 radiative, Stark and van der Waals damping
    (zero when absent)."""
    import pandas as pd
    path = Path(path)
    if molecular is None:
        stem = path.name.replace(".gz", "")
        molecular = stem.endswith(".20")
    if vacuum is None:
        vacuum = any(tag in path.name for tag in VACUUM_LISTS)
    if molecular:
        frame = pd.read_csv(_open(path), sep=r"\s+", header=None, usecols=[0, 1, 2, 3],
                            names=["wl", "code", "loggf", "elow"], dtype=float, engine="c")
        gr = np.zeros(len(frame))
        gs = np.zeros(len(frame))
        gw = np.zeros(len(frame))
        upper = None
    else:
        colspecs = [(0, 11), (11, 18), (18, 26), (26, 38), (44, 56), (62, 69), (69, 76), (76, 83)]
        frame = pd.read_fwf(_open(path), colspecs=colspecs, header=None,
                            names=["wl", "code", "loggf", "elow", "eup", "gr", "gs", "gw"])
        frame = frame.fillna(0.0)
        gr, gs, gw = (frame[c].to_numpy(float) for c in ("gr", "gs", "gw"))
        upper = np.abs(frame["eup"].to_numpy(float)) * CM_TO_EV
    code = frame["code"].to_numpy(float)
    wavelength = frame["wl"].to_numpy(float) * 10.0
    return {
        "wavelength": wavelength if vacuum else air_to_vacuum(wavelength),
        "code": code,
        "log_gf": frame["loggf"].to_numpy(float),
        "lower_ev": np.abs(frame["elow"].to_numpy(float)) * CM_TO_EV,
        "gamma_rad": gr, "gamma_stark": gs, "gamma_vdw": gw,
        "molecular": molecular,
        "upper_ev": upper,
    }


def species_name(code, molecular):
    if molecular:
        return MOLECULES.get(int(round(code)))
    return atomic_species(code)


def split_species(lines):
    """Yield (species name, index array) for each species in a line list."""
    codes = lines["code"]
    for code in np.unique(codes):
        name = species_name(code, lines["molecular"])
        if name is None:
            continue
        yield name, np.flatnonzero(codes == code)


def ionization_energies():
    """Return {(element, charge): ionization energy in eV} (Barklem & Collet 2016)."""
    from importlib.resources import files
    table = {}
    path = files("giantlayers.data").joinpath("continuum", "ionization_energies.dat")
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        element = parts[1]
        for charge, value in enumerate(parts[2:5]):
            if float(value) > 0:
                table[(element, charge)] = float(value)
    return table


def bound_lines(lines, species):
    """Mask of lines whose upper level lies below the ionization limit.

    Autoionizing transitions are part of the tabulated photoionization
    cross sections and their huge radiative widths would otherwise give
    unphysical Lorentzian wings over the whole spectrum.
    """
    upper = lines.get("upper_ev")
    if upper is None:
        return np.ones(len(lines["wavelength"]), bool)
    element = species.rstrip("+")
    charge = len(species) - len(element)
    limit = ionization_energies().get((element, charge))
    if limit is None:
        return np.ones(len(upper), bool)
    return upper < limit


# Solar isotopic fractions by (molecule code, Kurucz isotope label).
# The Kurucz label is the mass number of the "heavy" atom, with C2 using
# 12 = 12C12C, 13 = 12C13C and 33 = 13C13C, and CO/SiO also listing O isotopes.
_C12, _C13 = 0.98893, 0.01107
_N14, _N15 = 0.99636, 0.00364
_O16, _O17, _O18 = 0.99757, 0.00038, 0.00205
ISOTOPE_FRACTIONS = {
    106: {"12": _C12, "13": _C13},
    107: {"14": _N14, "15": _N15},
    108: {"16": _O16, "17": _O17, "18": _O18},
    112: {"24": 0.7899, "25": 0.1000, "26": 0.1101},
    114: {"28": 0.92223, "29": 0.04685, "30": 0.03092},
    606: {"12": _C12**2, "13": 2 * _C12 * _C13, "33": _C13**2},
    607: {"12": _C12 * _N14, "13": _C13 * _N14, "15": _C12 * _N15},
    608: {"12": _C12 * _O16, "13": _C13 * _O16, "17": _C12 * _O17, "18": _C12 * _O18},
    814: {"28": 0.92223 * _O16, "29": 0.04685 * _O16, "30": 0.03092 * _O16,
          "17": 0.92223 * _O17, "18": 0.92223 * _O18},
}


def read_kurucz_molecular(path):
    """Read a Kurucz molecular ``.asc`` list (wavelengths in nm, air above 200 nm).

    log gf is scaled by the solar isotopic fraction of each isotopologue;
    the lower level is the one with the smaller |E| (negative energies mark
    predicted levels and are kept for opacity purposes)."""
    import pandas as pd
    colspecs = [(0, 10), (10, 17), (22, 32), (37, 48), (48, 52), (68, 70)]
    frame = pd.read_fwf(_open(Path(path)), colspecs=colspecs, header=None,
                        names=["wl", "loggf", "e1", "e2", "code", "iso"],
                        dtype={"iso": str}, keep_default_na=False)
    code = frame["code"].to_numpy(int)
    iso = frame["iso"].astype(str).str.strip().to_numpy()
    frac = np.ones(len(frame))
    for c in np.unique(code):
        table = ISOTOPE_FRACTIONS.get(int(c), {})
        sel = code == c
        frac[sel] = [table.get(i, 1.0 if not table else 0.0) for i in iso[sel]]
    keep = frac > 0
    wl = frame["wl"].to_numpy(float) * 10.0
    wl = np.where(wl > 2000.0, air_to_vacuum(np.maximum(wl, 2000.0)), wl)
    e1 = np.abs(frame["e1"].to_numpy(float))
    e2 = np.abs(frame["e2"].to_numpy(float))
    n = int(keep.sum())
    return {
        "wavelength": wl[keep],
        "code": code[keep].astype(float),
        "log_gf": frame["loggf"].to_numpy(float)[keep] + np.log10(frac[keep]),
        "lower_ev": np.minimum(e1, e2)[keep] * CM_TO_EV,
        "gamma_rad": np.zeros(n), "gamma_stark": np.zeros(n), "gamma_vdw": np.zeros(n),
        "molecular": True, "upper_ev": None,
    }


def read_exomol(states_path, trans_path, nuclear_spin_degeneracy=1.0, chunksize=5_000_000,
                wavelength_range=(1000.0, 2.2e5)):
    """Read an ExoMol line list (``.states`` + ``.trans``, ``.bz2`` allowed).

    Returns the same dict as the other readers.  gf follows from the
    Einstein A:  g_l f = 1.4992 g_u A / ν²  (ν in cm⁻¹), with the ExoMol
    total degeneracy divided by the nuclear-spin factor so that it matches
    partition functions that exclude nuclear spin (as in Barklem & Collet).
    """
    import pandas as pd
    states = pd.read_csv(states_path, sep=r"\s+", header=None, usecols=[0, 1, 2],
                         names=["i", "E", "g"], dtype={"i": np.int64, "E": float, "g": float})
    n_states = int(states["i"].max()) + 1
    energy = np.full(n_states, np.nan)
    degeneracy = np.zeros(n_states)
    energy[states["i"].to_numpy()] = states["E"].to_numpy()
    degeneracy[states["i"].to_numpy()] = states["g"].to_numpy() / nuclear_spin_degeneracy
    del states
    out = {"wavelength": [], "log_gf": [], "lower_ev": []}
    lo, hi = wavelength_range
    for chunk in pd.read_csv(trans_path, sep=r"\s+", header=None, usecols=[0, 1, 2],
                             names=["u", "l", "A"], chunksize=chunksize,
                             dtype={"u": np.int64, "l": np.int64, "A": float}):
        u = chunk["u"].to_numpy()
        l = chunk["l"].to_numpy()
        nu = energy[u] - energy[l]
        lam = 1e8 / np.where(nu > 0, nu, np.nan)
        keep = np.isfinite(lam) & (lam > lo) & (lam < hi) & (chunk["A"].to_numpy() > 0)
        a = chunk["A"].to_numpy()[keep]
        gf = 1.4992 * degeneracy[u[keep]] * a / nu[keep]**2
        out["wavelength"].append(lam[keep])
        out["log_gf"].append(np.log10(gf))
        out["lower_ev"].append(energy[l[keep]] * CM_TO_EV)
    lines = {k: np.concatenate(v) for k, v in out.items()}
    n = len(lines["wavelength"])
    lines.update({"gamma_rad": np.zeros(n), "gamma_stark": np.zeros(n), "gamma_vdw": np.zeros(n),
                  "molecular": True, "upper_ev": None})
    return lines
