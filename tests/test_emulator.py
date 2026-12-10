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
