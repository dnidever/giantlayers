import numpy as np

from giantlayers.atmos.emulator import Emulator, features, is_emulator


def test_emulator_matches_hand_evaluation(tmp_path):
    rng = np.random.default_rng(0)
    n_in = features([[3500, 1.0, 0.0, 0.0, 0.0]]).shape[1]
    W0, b0 = rng.normal(size=(n_in, 8)), rng.normal(size=8)
    W1, b1 = rng.normal(size=(8, 71)), rng.normal(size=71)
    lt = np.round(np.arange(-5.0, 2.0001, 0.1), 2)
    path = tmp_path / "emu.npz"
    np.savez(path, emulator=1, n_layers=2, W0=W0, b0=b0, W1=W1, b1=b1,
             y_mean=np.full(71, 0.8), y_std=np.full(71, 0.1), log_tau=lt)
    assert is_emulator(path)
    p = [[3500, 1.0, -0.5, 0.25, 0.0]]
    h = features(p) @ W0 + b0
    h = h / (1 + np.exp(-h))
    expect = (h @ W1 + b1) * 0.1 + 0.8
    e = Emulator(path)
    assert np.allclose(e.ratio(p), expect)
    T, dist = e.start_temperature(lt, *p[0])
    assert np.allclose(T, 3500 * expect[0]) and np.isnan(dist)


def test_start_grid_file_is_not_an_emulator(tmp_path):
    path = tmp_path / "grid.npz"
    np.savez(path, params=np.zeros((1, 5)), ratios=np.ones((1, 71)))
    assert not is_emulator(path)


def test_default_source(tmp_path):
    n_in = features([[3500, 1.0, 0.0, 0.0, 0.0]]).shape[1]
    W0 = np.zeros((n_in, 71)); W0[7] = 1.0          # output = source flag
    lt = np.round(np.arange(-5.0, 2.0001, 0.1), 2)
    for src in (0, 1):
        path = tmp_path / f"emu{src}.npz"
        np.savez(path, emulator=1, n_layers=1, W0=W0, b0=np.zeros(71), y_mean=np.zeros(71),
                 y_std=np.ones(71), log_tau=lt, default_source=src)
        T, _ = Emulator(path).start_temperature(lt, 1000.0, 1.0)
        assert np.allclose(T, 1000.0 * src)


def test_gl_box_switches_source(tmp_path):
    n_in = features([[3500, 1.0, 0.0, 0.0, 0.0]]).shape[1]
    W0 = np.zeros((n_in, 71)); W0[7] = 1.0          # output = source flag
    lt = np.round(np.arange(-5.0, 2.0001, 0.1), 2)
    path = tmp_path / "emu.npz"
    np.savez(path, emulator=1, n_layers=1, W0=W0, b0=np.zeros(71), y_mean=np.zeros(71),
             y_std=np.ones(71), log_tau=lt, gl_box=np.array([2800, 4000, -0.5, 1.5]))
    e = Emulator(path)
    assert np.allclose(e.start_temperature(lt, 3500.0, 1.0)[0], 3500.0)
    assert np.allclose(e.start_temperature(lt, 3500.0, 2.5)[0], 0.0)
    assert np.allclose(e.start_temperature(lt, 4500.0, 1.0)[0], 0.0)


def test_gl_mask_switches_source(tmp_path):
    n_in = features([[3500, 1.0, 0.0, 0.0, 0.0]]).shape[1]
    W0 = np.zeros((n_in, 71)); W0[7] = 1.0          # output = source flag
    lt = np.round(np.arange(-5.0, 2.0001, 0.1), 2)
    mask = np.array([[2800, -0.5, 1.5], [3400, -0.5, 2.0], [4000, -0.5, 3.0],
                     [4250, 0.0, 3.0], [5500, 2.5, 3.0]])
    path = tmp_path / "emu.npz"
    np.savez(path, emulator=1, n_layers=1, W0=W0, b0=np.zeros(71), y_mean=np.zeros(71),
             y_std=np.ones(71), log_tau=lt, gl_box=np.array([2800, 5500, -0.5, 3.0]),
             gl_mask=mask)
    e = Emulator(path)
    for teff, logg, src in [(3500, 2.0, 1), (3000, 2.0, 0), (4000, 3.0, 1),
                            (5500, 3.0, 1), (5500, 0.0, 0), (4250, -0.25, 0),
                            (2800, -0.499997, 1), (2700, 0.0, 0), (5600, 3.0, 0)]:
        assert e.source_for(teff, logg) == src, (teff, logg)
        assert np.allclose(e.start_temperature(lt, float(teff), logg)[0], teff * src)
