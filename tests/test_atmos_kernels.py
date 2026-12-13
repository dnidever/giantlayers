"""The batched and blocked kernels of giantlayers.atmos agree with the
one-layer / one-wavelength forms they replace."""

import json
from importlib.resources import files

import numpy as np
import pytest


def _sphere(n=24, nl=19, seed=3):
    rng = np.random.default_rng(seed)
    tau = np.logspace(-5, 2, n)
    R, H = 1e13, 3e11
    r = R - H * np.log(tau / tau[-1]) * 0.05
    r = np.sort(r)[::-1]
    chi = (tau / H)[:, None] * rng.uniform(0.3, 3.0, (1, nl)) * (1 + 0.2 * rng.random((n, nl)))
    eps = rng.uniform(0.3, 1.0, (n, nl))
    T = 3000 + 2000 * np.log10(tau / tau[0]) / 7
    B = (T[:, None] / 3000.0)**4 * rng.uniform(0.5, 2.0, (1, nl))
    return r, chi, eps, B


@pytest.mark.parametrize("spherical", [True, False])
def test_transfer_blocks_match_single_wavelengths(spherical):
    """Wavelengths solved together in SIMD blocks give each column's own solution."""
    from giantlayers.atmos import transfer as tr
    r, chi, eps, B = _sphere()
    nl = chi.shape[1]          # 19: two full blocks of 8 and a remainder
    if spherical:
        g = tr.spherical_geometry(r, 6)
    else:
        g = tr.plane_parallel_geometry(np.sort(r[0] - r), 4)
    top = 0.01 * chi[0] / chi[0].max()
    full = tr.solve(g, chi, eps, B, iterations=2, top_tau=top)
    for l in (0, 7, 8, 15, 16, 18):
        one = tr.solve(g, chi[:, l:l + 1], eps[:, l:l + 1], B[:, l:l + 1], iterations=2,
                       top_tau=top[l:l + 1])
        for key in ("J", "H", "f"):
            np.testing.assert_array_equal(full[key][:, l], one[key][:, 0])
        assert full["h"][l] == one["h"][0]


def test_linearize_sums_over_wavelengths():
    from giantlayers.atmos import transfer as tr
    r, chi, eps, B = _sphere(n=16, nl=11)
    n, nl = chi.shape
    rng = np.random.default_rng(5)
    f = np.full((n, nl), 1 / 3.0)
    h = np.full(nl, 0.5)
    J, H, _ = tr.moment_solution(r, chi, eps, f, h, B, True)
    kap, dkap = rng.uniform(1, 2, (n, nl)), rng.uniform(-1e-3, 1e-3, (n, nl))
    dB = 4 * B / 3000.0
    dl = rng.uniform(-1e-3, 1e-3, (n, nl))
    dlj = np.where(np.arange(n)[:, None] < 6, dl, 0.0)
    w = rng.uniform(0.5, 1.5, nl)
    full = tr.linearize(r, chi, eps, kap, dkap, f, h, B, dB, J, H, dl, w, True, True, dlj)
    parts = [tr.linearize(r, chi[:, [l]], eps[:, [l]], kap[:, [l]], dkap[:, [l]], f[:, [l]],
                          h[[l]], B[:, [l]], dB[:, [l]], J[:, [l]], H[:, [l]], dl[:, [l]],
                          w[[l]], True, True, dlj[:, [l]]) for l in range(nl)]
    for i in range(4):
        ref = sum(p[i] for p in parts)
        np.testing.assert_allclose(full[i], ref, rtol=1e-11, atol=1e-11 * np.abs(ref).max())


def test_planck_and_rosseland_kernels():
    from giantlayers.atmos.opacity import _rosseland, planck_lambda, planck_layers
    lam = np.geomspace(1250.0, 2e5, 3001)
    T = np.array([1500.0, 3600.0, 9000.0])
    B, dB = planck_layers(lam, T)
    rng = np.random.default_rng(2)
    a, s = rng.uniform(1e-3, 10, (3, len(lam))), rng.uniform(0, 1e-2, (3, len(lam)))
    w = np.gradient(lam)
    kr = _rosseland(lam, w, T, a, s)
    for k, t in enumerate(T):
        b, db = planck_lambda(lam, t)
        ok = b > 1e-280
        np.testing.assert_allclose(B[k][ok], b[ok], rtol=1e-13)
        np.testing.assert_allclose(dB[k][ok], db[ok], rtol=1e-13)
        ref = np.sum(w * db) / np.sum(w * db / (a[k] + s[k]))
        assert kr[k] == pytest.approx(ref, rel=1e-12)


def test_continuum_layers_match_per_layer():
    from giantlayers.atmos.continuum import Continuum
    from giantlayers.atmos.linetables import wavelength_grid
    from giantlayers.lte_chemistry import Thermochemistry
    chem = Thermochemistry(extend_to=20000.0)
    ab = json.load(open(files("giantlayers.examples").joinpath("solar-gs98.json")))
    cont = Continuum(wavelength_grid(1250.0, 2e5, 300.0))
    T = np.array([2200.0, 3000.0, 4200.0, 6500.0, 11000.0])
    P = np.array([1e1, 1e3, 1e4, 1e5, 1e4])
    gases = [chem.solve(t, p, ab) for t, p in zip(T, P)]
    a, s = cont.opacity_layers(T, gases)
    for k, (t, gas) in enumerate(zip(T, gases)):
        a1, s1 = cont.opacity(t, gas.electron_density, gas.mass_density, gas.number_densities,
                              gas.partition_functions)
        np.testing.assert_allclose(a[k], a1, rtol=1e-13, atol=1e-300)
        np.testing.assert_allclose(s[k], s1, rtol=1e-13, atol=1e-300)


def _write_tables(path, nl=700, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.geomspace(3000.0, 9000.0, nl)
    temps = np.linspace(11000.0, 1200.0, 7)       # stored hot to cool, as the real tables
    for name, npp in (("Fe", 3), ("Ti", 3), ("CO", 1), ("TiO", 1)):
        table = rng.uniform(-30, -15, (len(temps), npp, nl))
        table[:, :, rng.random(nl) < 0.6] = -38.0  # sparse: no lines there
        np.savez(path / f"{name}.npz", log_sigma=table.astype(np.float16), grid=grid,
                 temps=temps, log_p=np.array([0.0, 2.5, 5.0])[:npp])
    return grid


def test_line_tables_blocked_sum_and_cache(tmp_path):
    from giantlayers.atmos.opacity import LineTables, _line_sum
    (tmp_path / "tables").mkdir()
    _write_tables(tmp_path / "tables")
    lt = LineTables(tmp_path / "tables")
    T = np.array([1500.0, 2900.0, 3600.0, 5200.0, 10500.0])
    lp = np.array([0.5, 1.7, 3.3, 4.9, 2.0])
    w = np.random.default_rng(1).uniform(0, 1e3, (len(T), len(lt.names)))
    w[1, 2] = 0.0
    blocked = lt.opacity(T, lp, w)
    ref = _line_sum(lt.offsets, lt.idx_offsets, lt.indices, lt.values, lt.n_t, len(lt.logp_grid),
                    lt.theta_grid, lt.logp_grid, lt.species_np, 5040.0 / T, lp, w,
                    len(lt.wavelengths))
    np.testing.assert_array_equal(blocked, ref)
    # prepared cache: built on first use, then loaded memory-mapped
    cache = tmp_path / "cache"
    built = LineTables(tmp_path / "tables", cache=cache)
    assert (cache / "meta.json").is_file()
    loaded = LineTables(tmp_path / "tables", cache=cache)
    assert loaded.names == lt.names
    np.testing.assert_array_equal(loaded.opacity(T, lp, w), blocked)
    np.testing.assert_array_equal(built.opacity(T, lp, w), blocked)
    keep = np.arange(0, len(lt.wavelengths), 3)
    np.testing.assert_array_equal(loaded.subset(keep).opacity(T, lp, w),
                                  lt.subset(keep).opacity(T, lp, w))
    # a changed table set invalidates the cache
    _write_tables(tmp_path / "tables", seed=9)
    fresh = LineTables(tmp_path / "tables", cache=cache)
    np.testing.assert_array_equal(fresh.values, LineTables(tmp_path / "tables").values)
