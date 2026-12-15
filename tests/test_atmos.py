"""Unit tests for the opacity-sampling atmosphere package (giantlayers.atmos)."""

import math

import numpy as np
import pytest


def test_voigt_matches_faddeeva():
    from scipy.special import wofz
    from giantlayers.atmos.linetables import _voigt
    for a in (1e-4, 1e-2, 0.3, 3.0):
        for v in (0.0, 0.5, 2.0, 8.0, 50.0):
            ref = wofz(v + 1j * a).real
            assert _voigt(a, v) == pytest.approx(ref, rel=2e-3, abs=1e-12)


def test_continuum_table_parses():
    from giantlayers.atmos.continuum import read_jonabs
    comps = read_jonabs()
    assert len(comps) == 52
    assert all(c.values.shape == (len(c.temperatures), len(c.wavelengths)) for c in comps)


def test_holtsmark_normalised():
    from giantlayers.atmos.hydrogen import holtsmark_table
    lb, lh = holtsmark_table(400)
    beta = np.exp(lb)
    total = np.trapezoid(np.exp(lh) * beta, lb) + 2 / 3 * 1.496 * beta[-1]**-1.5
    assert total == pytest.approx(1.0, rel=0.02)


def _gray(teff=5000.0, n=60):
    sig = 5.670374e-5
    tau = np.logspace(-5, 2, n)
    T = (0.75 * teff**4 * (tau + 2 / 3))**0.25
    B = (sig * T**4 / np.pi)[:, None]
    return sig, tau, B


@pytest.mark.parametrize("eps", [1.0, 0.1])
def test_plane_parallel_gray_flux(eps):
    from giantlayers.atmos import transfer as tr
    sig, tau, B = _gray()
    chi = np.ones((len(tau), 1))
    g = tr.plane_parallel_geometry(tau, 6)
    r = tr.solve(g, chi, np.full_like(chi, eps), B, iterations=4)
    F = 4 * np.pi * r["H"][:, 0] / (sig * 5000.0**4)
    assert np.all(np.abs(F - 1) < 0.03)


def test_spherical_moment_equation_conserves_flux():
    """Discrete identity: Δ(r² H) equals the energy source r² χ ε (J − B) Δr."""
    from giantlayers.atmos import transfer as tr
    sig, tau, B = _gray()
    n = len(tau)
    R, H = 1e12, 2e10
    r = R - H * np.log(tau)
    chi = (tau / H)[:, None]
    eps = np.full((n, 1), 0.5)
    g = tr.spherical_geometry(r, 8)
    sol = tr.solve(g, chi, eps, B, iterations=3)
    J, Hint, q = sol["J"][:, 0], sol["H"][:, 0], sol["q"][:, 0]
    rm2 = (0.5 * (r[1:] + r[:-1]))**2
    flux = rm2 * Hint
    dx = 0.5 * (q[1:] * chi[1:, 0] + q[:-1] * chi[:-1, 0]) * np.abs(np.diff(r))
    k = np.arange(1, n - 1)
    source = 0.5 * (dx[k - 1] + dx[k]) * r[k]**2 / q[k] * eps[k, 0] * (J[k] - B[k, 0])
    assert np.allclose(flux[k] - flux[k - 1], source, rtol=1e-6, atol=1e-8 * np.abs(flux).max())


def test_kurucz_molecular_reader(tmp_path):
    from giantlayers.atmos.linelists import read_kurucz_molecular
    text = ("  292.5406 -7.204 23.5  9015.108 23.5 -43188.402 607X04 1 23A22F1   12 617\n"
            "  292.5875 -7.203 23.5  9101.999 23.5 -43269.808 607X04 2 24A22E2   13 617\n")
    path = tmp_path / "cn.asc"
    path.write_text(text)
    d = read_kurucz_molecular(path)
    assert len(d["wavelength"]) == 2
    # air → vacuum near 2925 Å adds about 0.86 Å
    assert d["wavelength"][0] == pytest.approx(2926.26, abs=0.05)
    # 13C14N line carries the 13C fraction
    assert d["log_gf"][1] - (-7.203) == pytest.approx(math.log10(0.01107 * 0.99636), abs=1e-3)
    assert d["lower_ev"][0] == pytest.approx(9015.108 / 8065.544, rel=1e-4)


def test_grids():
    from giantlayers.atmos.model import _default_grid, computation_grid
    g = _default_grid()
    assert len(g) == 56 and g[0] == -5.0 and g[-1] == 2.0
    c = computation_grid(0.05)
    assert set(np.round(g, 3)) <= set(np.round(c, 3))
    assert np.allclose(np.diff(c[c >= 0.5]), 0.05)


def test_exomol_xsec_table(tmp_path):
    h5py = pytest.importorskip("h5py")
    from giantlayers.atmos.xsec import build_species_xsec

    nu = np.linspace(1000.0, 5000.0, 401)
    t = np.array([1000.0, 2000.0, 3000.0])
    p = np.array([1e-4, 1e-3])
    sig = np.ones((2, 3, nu.size)) * 1e-20
    sig[:, 1, :] = 1e-19
    path = tmp_path / "x.h5"
    with h5py.File(path, "w") as f:
        f["t"], f["p"], f["bin_edges"], f["xsecarr"] = t, p, nu, sig
    grid = np.array([15000.0, 30000.0, 1e8 / 3000.0, 1e8 / 9000.0])   # last outside
    temps, logp, table, floor = build_species_xsec(path, grid)
    assert table.shape == (len(temps), 1, 4)
    k = int(np.argmin(np.abs(temps - 2000.0)))
    assert abs(table[k, 0, 2] - np.interp(temps[k], t, np.log10(sig[0, :, 0]))) < 1e-6
    assert table[-1, 0, 2] == pytest.approx(-20.0)         # clamped above 3000 K
    assert table[k, 0, 3] == -60.0                          # outside the ExoMol range


def test_exomol_line_reader(tmp_path):
    from giantlayers.atmos.linelists import read_exomol
    (tmp_path / "x.states").write_text("1 0.000000 2 0\n2 1000.000000 6 1\n3 20000.0 4 1\n")
    (tmp_path / "x.trans").write_text("2 1 10.0\n3 1 1.0e7\n3 2 0.0\n")
    lines = read_exomol(tmp_path / "x.states", tmp_path / "x.trans")
    assert len(lines["wavelength"]) == 2   # A = 0 dropped
    np.testing.assert_allclose(lines["wavelength"], [1e5, 5000.0])
    np.testing.assert_allclose(10**lines["log_gf"], [1.4992 * 6 * 10.0 / 1000.0**2,
                                                     1.4992 * 4 * 1e7 / 20000.0**2])
    np.testing.assert_allclose(lines["lower_ev"], [0.0, 0.0])


def test_chemistry_extension():
    from giantlayers.lte_chemistry import Thermochemistry
    base = Thermochemistry()
    ext = Thermochemistry(extend_to=20000.0)
    assert ext.temperatures[:len(base.temperatures)] == base.temperatures
    assert ext.temperatures[-1] == 20000.0
    ab = {"H": 12.0, "He": 10.93, "C": 8.39, "N": 7.78, "O": 8.66, "Fe": 7.45}
    for t in (4000.0, 9500.0):
        a, b = base.solve(t, 1e3, ab), ext.solve(t, 1e3, ab)
        assert a.electron_density == pytest.approx(b.electron_density, rel=1e-9)
    hot = ext.solve(15000.0, 1e3, ab)
    n = hot.number_densities
    assert n["H+"] > n["H"]                      # hydrogen mostly ionized
    assert hot.partition_functions["Fe"] > base.solve(10000.0, 1e3, ab).partition_functions["Fe"]


def test_start_grid_interpolation(tmp_path):
    from giantlayers.atmos.startgrid import LOG_TAU, StartGrid
    params = np.array([[3000.0, 0.0, 0.0, 0.0, 0.0], [3500.0, 0.0, 0.0, 0.0, 0.0]])
    ratios = np.array([np.full(len(LOG_TAU), 0.8), np.full(len(LOG_TAU), 0.9)], np.float32)
    np.savez(tmp_path / "g.npz", params=params, ratios=ratios, log_tau=LOG_TAU,
             names=np.array(["a", "b"]))
    g = StartGrid(tmp_path / "g.npz")
    T, d = g.start_temperature(np.array([-2.0, 0.0]), 3000.0, 0.0)
    np.testing.assert_allclose(T, 2400.0)          # exact match uses that model
    assert d == 0.0
    T, d = g.start_temperature(np.array([0.0]), 3250.0, 0.0)
    np.testing.assert_allclose(T, 3250.0 * 0.85, rtol=1e-6)   # equidistant: mean ratio


def test_start_grid_path_resolution():
    from giantlayers.atmos.cli import _start_grid_path
    assert _start_grid_path("none") is None
    assert _start_grid_path(None) is None
    assert _start_grid_path("idx.npz") == "idx.npz"
    auto = _start_grid_path("auto")
    # the packaged emulator is preferred; the start-grid index is the fallback
    assert auto is None or auto.endswith(("atmos_emulator.npz", "atmos_startgrid.npz"))


def test_start_grid_composition_from_mixture():
    import argparse
    from giantlayers.atmos.cli import _MARCS_SOLAR, _composition
    a = argparse.Namespace(abundances=None, metallicity=-1.0, alpha=0.4)
    assert _composition(a, {}) == (-1.0, 0.4)
    a.abundances = "mix.json"
    ab = {e: v - 1.0 + (0.4 if e != "Fe" else 0.0) for e, v in _MARCS_SOLAR.items()}
    mh, am = _composition(a, ab)
    assert abs(mh + 1.0) < 1e-9 and abs(am - 0.4) < 1e-9


def test_chemistry_c_over_o_near_unity():
    import json
    from importlib.resources import files
    from giantlayers.lte_chemistry import Thermochemistry
    ch = Thermochemistry(extend_to=20000)
    ab = json.load(open(files("giantlayers.examples").joinpath("solar-gs98.json")))
    ab = {k: (v - 1.0 if k not in ("H", "He") else v) for k, v in ab.items()}
    ab["C"] = ab["O"] - 0.02
    state = ch.solve(1337.0, 0.05, ab)
    assert state.number_densities["CO"] > 0


def test_start_grid_ties_included():
    import numpy as np
    from giantlayers.atmos.startgrid import StartGrid, SCALES
    sg = StartGrid.__new__(StartGrid)
    sg.params = np.array([[3000 + 100 * i, 0.0, 0.0, 0.0, 0.0] for i in range(-4, 5)], float)
    idx, d = sg.nearest(3000, 0.0, k=2)
    # the k-th neighbour (±100 K) ties: both are kept
    assert sorted(idx.tolist()) == [3, 4, 5]
    assert np.allclose(sorted(d), [0, 100 / SCALES[0], 100 / SCALES[0]])


def test_aitken_acceleration_of_creeping_layers():
    import numpy as np
    from giantlayers.atmos.model import Atmosphere, Settings
    atm = Atmosphere.__new__(Atmosphere)
    atm.s = Settings(teff=3500, logg=0.0, accelerate=True)
    atm.T = np.full(4, 2000.0)
    atm._kc = 3
    out = None
    # layers 0-1 shrink by r = 0.9; layer 2 flips sign; layer 3 is below kc
    for d, flip in ((10.0, 1), (9.0, -1), (8.1, 1)):
        out = atm._accelerate(np.array([d, d, flip * d, d]))
    # layers 0 and 1 creep geometrically: step extrapolated to 8.1/(1-0.9) = 81 K
    assert np.allclose(out[:2], 81.0)
    assert out[2] == 8.1 and out[3] == 8.1    # unchanged


def test_linearize_chi_terms_match_finite_differences():
    import numpy as np
    from giantlayers.atmos import transfer as tr
    rng = np.random.default_rng(1)
    n, nl = 20, 3
    tau = np.logspace(-4, 2, n)
    chi = rng.uniform(0.5, 2, nl)[None, :] * (1 + 0.3 * rng.random((n, nl)))
    radius = -np.concatenate([[0], np.cumsum(np.diff(tau) / chi[1:].mean(1))])
    eps = rng.uniform(0.5, 1, (n, nl))
    B = np.linspace(1, 5, n)[:, None] * rng.uniform(0.8, 1.2, (n, nl))
    f = np.full((n, nl), 1 / 3.0)
    h = np.full(nl, 0.5)
    J, H, _ = tr.moment_solution(radius, chi, eps, f, h, B, False)
    w = np.ones(nl)
    kap = rng.uniform(1, 2, (n, nl))
    z0 = np.zeros((n, nl))
    for e in (3, 10, n - 1):
        dl = np.zeros((n, nl))
        dl[e] = 1.0
        _, dRE, _, _ = tr.linearize(radius, chi, eps, kap, z0, f, h, B, z0, J, H, dl, w, False, True, dl)
        hh = 1e-4
        cp, cm = chi.copy(), chi.copy()
        cp[e] *= np.exp(hh)
        cm[e] *= np.exp(-hh)
        Jp = tr.moment_solution(radius, cp, eps, f, h, B, False)[0]
        Jm = tr.moment_solution(radius, cm, eps, f, h, B, False)[0]
        num = (w * kap * (Jp - Jm) / (2 * hh)).sum(axis=1)
        assert np.max(np.abs(num - dRE[:, e])) < 1e-3 * np.max(np.abs(num))


def test_collapsed_radius_raises_runtime_error():
    """A zero-thickness layer must raise the CLI-recognized RuntimeError, not a numba error."""
    import pytest
    from giantlayers.atmos import transfer as tr
    n, nl = 6, 4
    radius = np.array([6.0, 5.0, 4.0, 4.0, 2.0, 1.0])
    ones = np.ones((n, nl))
    with pytest.raises(RuntimeError, match="depth scale collapsed"):
        tr.moment_solution(radius, ones, 0.5 * ones, ones / 3, np.full(nl, 0.5), ones, True)


def test_anderson_mixing_breaks_a_limit_cycle():
    """Anderson mixing finds the fixed point of an overshooting linear map in a few steps."""
    from types import SimpleNamespace
    from giantlayers.atmos.model import Atmosphere
    rng = np.random.default_rng(1)
    n = 6
    xstar = 3000.0 + 100.0 * rng.random(n)
    M = np.diag(1.6 + 0.35 * rng.random(n))      # plain iteration overshoots: x - x* -> (1 - M)(x - x*)
    atm = Atmosphere.__new__(Atmosphere)
    atm.s = SimpleNamespace(anderson=4, anderson_start_dT=30.0, anderson_beta=1.0, max_dlnT=0.1)
    atm._kc = n
    atm.T = xstar + 5.0 * rng.standard_normal(n)
    plain = atm.T.copy()
    for _ in range(12):
        atm._raw_dT = M @ (xstar - atm.T)
        atm.T = atm.T + atm._anderson(atm._raw_dT.copy())
        plain = plain + M @ (xstar - plain)
    assert np.max(np.abs(atm.T - xstar)) < 1e-6
    assert np.max(np.abs(plain - xstar)) > 1e-2


def test_residuals_without_linearization_match_linearize():
    """Iterations that reuse the Jacobian compute RE and F directly; they must
    equal the residuals that transfer.linearize returns."""
    from giantlayers.atmos import transfer as tr
    rng = np.random.default_rng(3)
    n, nl = 14, 7
    radius = np.linspace(1.3, 1.0, n) * 1e13
    chi = rng.uniform(0.5, 2, (n, nl)) * np.logspace(-14, -8, n)[:, None]
    eps = rng.uniform(0.5, 1, (n, nl))
    B = np.linspace(1, 5, n)[:, None] * rng.uniform(0.8, 1.2, (n, nl))
    f = np.full((n, nl), 1 / 3.0)
    h = np.full(nl, 0.5)
    J, H, _ = tr.moment_solution(radius, chi, eps, f, h, B, True)
    w = rng.uniform(0.5, 1.5, nl)
    kap = rng.uniform(1, 2, (n, nl))
    z0 = np.zeros((n, nl))
    RE, _, F, _ = tr.linearize(radius, chi, eps, kap, z0, f, h, B, z0, J, H, z0, w, True)
    np.testing.assert_allclose(np.sum(w * kap * (J - B), axis=1), RE, rtol=1e-12,
                               atol=1e-12 * np.abs(RE).max())
    np.testing.assert_allclose(np.sum(w * H, axis=1), F, rtol=1e-12, atol=1e-12 * np.abs(F).max())
