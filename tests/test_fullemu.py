import os
from pathlib import Path

import numpy as np
import pytest

from giantlayers.atmos.emulator import features, is_emulator
from giantlayers.atmos.fullemu import (FullEmulator, default_path, forward, inverse,
                                       is_full_emulator)

LT = np.array([-5.0, -4.8, -4.6, -4.4, -4.2, -4.0, -3.8, -3.6, -3.4, -3.2, -3.0, -2.9, -2.8, -2.7,
               -2.6, -2.5, -2.4, -2.3, -2.2, -2.1, -2.0, -1.9, -1.8, -1.7, -1.6, -1.5, -1.4, -1.3,
               -1.2, -1.1, -1.0, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1,
               0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
COLUMNS = ["lgTau5", "Depth", "T", "Pe", "Pg", "Prad", "Pturb", "KappaRoss", "Density", "Mu",
           "Vconv", "Fconv/F", "RHOX", "lgPgas", "H I", "H-", "H2", "H2+", "H2O", "OH", "CH",
           "CO", "CN", "C2", "N2", "O2", "NO", "NH", "TiO", "C2H2", "HCN", "C2H", "HS", "SiH",
           "C3H", "C3", "CS", "SiC", "SiC2", "NS", "SiN", "SiO", "SO", "S2", "SiS", "Other"]
MASK = np.array([[3000.0, -0.5, 1.5], [4000.0, -0.5, 3.0], [5000.0, 1.5, 3.0]])
REF = Path(os.environ.get("GIANTLAYERS_MARCS_REF", Path.home() / (
    "atmos/MARCS_v3_2016/mod_z+0.00/s4000_g+1.5_m1.0_t02_x3_z+0.00_a+0.00_"
    "c+0.00_n+0.00_o+0.00_r+0.00_s+0.00.mod")))


def tiny_network(tmp_path):
    rng = np.random.default_rng(1)
    fitted = [c for c in COLUMNS if c != "Pturb"]
    n_out = len(fitted) * len(LT) + 1
    n_in = features([[3500, 1.0, 0.0, 0.0, 0.0]]).shape[1]
    W0, b0 = rng.normal(size=(n_in, 6)), rng.normal(size=6)
    W1, b1 = rng.normal(size=(6, n_out)) * 0.1, rng.normal(size=n_out) * 0.1
    path = tmp_path / "full.npz"
    np.savez(path, emulator=1, emulator_full=1, n_layers=2, W0=W0, b0=b0, W1=W1, b1=b1,
             y_mean=np.zeros(n_out), y_std=np.ones(n_out), log_tau=LT, columns=np.array(COLUMNS),
             out_cols=np.array(fitted + ["logR"]), const_cols=np.array(["Pturb"]),
             const_vals=np.array([0.0]), gl_mask=MASK)
    return path, (W0, b0, W1, b1), fitted


def test_predict_matches_hand_evaluation(tmp_path):
    path, (W0, b0, W1, b1), fitted = tiny_network(tmp_path)
    assert is_full_emulator(path) and not is_emulator(path)
    p = [[3500.0, 1.0, -0.5, 0.25, 0.0]]
    h = features(p, 1.0) @ W0 + b0
    y = (h / (1 + np.exp(-h))) @ W1 + b1
    e = FullEmulator(path)
    assert np.allclose(e.raw(p), y)                         # inside the mask: source 1
    q = e.predict(p)
    nd = len(LT)
    for j, c in enumerate(fitted):
        assert np.allclose(q[c], inverse(c, y[:, j * nd:(j + 1) * nd], 3500.0, 1.0)), c
    assert np.allclose(q["Pturb"], 0.0)
    assert np.allclose(q["Radius"], np.sqrt(6.674e-8 * 1.989e33 / 10.0))
    for c in ("T", "Pg", "Depth", "Vconv", "CO"):          # the transforms invert each other
        v = np.abs(q[c]) + 1.0 if c in ("Pg", "Vconv") else q[c]
        assert np.allclose(inverse(c, forward(c, v, 3500.0, 1.0), 3500.0, 1.0), v)


def test_source_follows_the_footprint(tmp_path):
    e = FullEmulator(tiny_network(tmp_path)[0])
    assert e.source_for(3500, 2.0) == 1.0       # between the 3000 and 4000 K rows: log g up to 2.25
    assert e.source_for(3500, 2.5) == 0.0
    assert e.source_for(4500, 0.0) == 0.0       # lower edge at 4500 K is 0.5
    assert e.source_for(6000, 3.0) == 0.0


@pytest.mark.skipif(default_path() is None, reason="no packaged full-atmosphere emulator")
def test_packaged_network():
    e = FullEmulator()
    p = [4500.0, 2.0, -0.5, 0.25, 0.0]
    q = e.predict([p])
    assert set(COLUMNS) <= set(q) and all(q[c].shape == (1, 56) for c in COLUMNS)
    assert all(np.all(np.isfinite(q[c])) for c in COLUMNS)
    T = q["T"][0]
    assert 3500 < T[list(e.log_tau).index(0.0)] < 5500 and np.all(np.diff(T[30:]) > 0)
    assert np.all(np.diff(np.log10(q["Pg"][0])) > 0)
    assert e.source_for(4500, 2.0) == 1.0 and e.source_for(5500, 0.0) == 0.0
    assert e.source_for(3000, 1.0) == 1.0 and e.source_for(3000, 2.5) == 0.0


@pytest.mark.skipif(default_path() is None or not REF.is_file(),
                    reason="needs the packaged emulator and the solar MARCS reference model")
def test_write_mod_reads_back(tmp_path):
    from giantlayers.marcs_writer import read_document
    e = FullEmulator()
    out = tmp_path / "emulated.mod"
    e.write_mod([4500.0, 2.0, -0.5, 0.25, 0.0], out, REF)
    d = read_document(out)
    assert len(d.structure) == 56 and "not a converged model" in d.header[1]
    ref = read_document(REF)
    assert abs(d.abundances[25] - (ref.abundances[25] - 0.5)) < 0.011           # Fe scaled by [M/H]
    assert abs(d.abundances[7] - (ref.abundances[7] - 0.25)) < 0.011            # O by [M/H] + [α/M]
    assert abs(d.abundances[5] - (ref.abundances[5] - 0.5)) < 0.011             # C: ref + [M/H] + [C/M]


def test_cool_network_blend(tmp_path):
    main, _, _ = tiny_network(tmp_path)
    (tmp_path / "c").mkdir()
    cool, _, _ = tiny_network(tmp_path / "c")
    with np.load(cool) as d:                    # a different cool network: shift the output mean
        z = dict(d)
    z["y_mean"] = z["y_mean"] + 1.0
    np.savez(cool, **z)
    a, c = FullEmulator(main, cool_path=False), FullEmulator(main, cool_path=cool)
    p = np.array([[t, 1.0, 0.0, 0.0, 0.0] for t in (3000.0, 3400.0, 3550.0, 3700.0, 4500.0)])
    d = (c.raw(p, 1.0) - a.raw(p, 1.0)).mean(1)
    assert np.allclose(d, [1.0, 1.0, 0.5, 0.0, 0.0])


@pytest.mark.skipif(default_path() is None, reason="no packaged full-atmosphere emulator")
def test_packaged_cool_network_is_used():
    e = FullEmulator()
    assert e.cool is not None
    p = [[3100.0, 0.5, 0.0, 0.0, 0.0], [4500.0, 2.0, 0.0, 0.0, 0.0]]
    r, r0 = e.raw(p), FullEmulator(cool_path=False).raw(p)
    assert not np.allclose(r[0], r0[0]) and np.allclose(r[1], r0[1])
    assert np.all(np.isfinite(e.predict(p)["T"]))
