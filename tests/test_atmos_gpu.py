"""CUDA kernels of giantlayers.atmos.gpu against the CPU kernels.

Runs on a GPU, or in numba's CUDA simulator:
    NUMBA_ENABLE_CUDASIM=1 python -m pytest tests/test_atmos_gpu.py
Skipped otherwise."""

import json
import os
from importlib.resources import files

import numpy as np
import pytest

from .test_atmos_kernels import _sphere, _write_tables

gpu = pytest.importorskip("giantlayers.atmos.gpu")
pytestmark = pytest.mark.skipif(
    not (gpu.available() or os.environ.get("NUMBA_ENABLE_CUDASIM") == "1"),
    reason="no CUDA device (set NUMBA_ENABLE_CUDASIM=1 to use the simulator)")


def test_gpu_line_opacity(tmp_path):
    from giantlayers.atmos.opacity import LineTables
    _write_tables(tmp_path, nl=90)
    lt = LineTables(tmp_path)
    T = np.array([1500.0, 3600.0, 10500.0])
    lp = np.array([0.5, 3.3, 2.0])
    w = np.random.default_rng(1).uniform(0, 1e3, (len(T), len(lt.names)))
    w[1, 2] = 0.0
    ref = lt.opacity(T, lp, w)
    lt.gpu = gpu.Backend(min_points=0)
    np.testing.assert_allclose(lt.opacity(T, lp, w), ref, rtol=1e-13, atol=0)


def test_gpu_continuum():
    from giantlayers.atmos.continuum import Continuum
    from giantlayers.lte_chemistry import Thermochemistry
    chem = Thermochemistry(extend_to=20000.0)
    ab = json.load(open(files("giantlayers.examples").joinpath("solar-gs98.json")))
    cont = Continuum(np.geomspace(1300.0, 1.5e5, 70))
    T = np.array([2200.0, 4200.0, 11000.0])
    gases = [chem.solve(t, p, ab) for t, p in zip(T, (1e1, 1e4, 1e4))]
    a, s = cont.opacity_layers(T, gases)
    cont.gpu = gpu.Backend(min_points=0)
    ag, sg = cont.opacity_layers(T, gases)
    np.testing.assert_allclose(ag, a, rtol=1e-13, atol=0)
    np.testing.assert_allclose(sg, s, rtol=1e-13, atol=0)


@pytest.mark.parametrize("spherical", [True, False])
def test_gpu_transfer(spherical):
    from giantlayers.atmos import transfer as tr
    r, chi, eps, B = _sphere(n=12, nl=5)
    g = tr.spherical_geometry(r, 4) if spherical else tr.plane_parallel_geometry(np.sort(r[0] - r), 3)
    top = 0.01 * chi[0] / chi[0].max()
    ref = tr.solve(g, chi, eps, B, iterations=2, top_tau=top)
    out = tr.solve(g, chi, eps, B, iterations=2, top_tau=top, gpu=gpu.Backend(min_points=0))
    for key in ("J", "H", "q", "f", "h", "H_surface", "J_formal"):
        # device FMA contraction changes the last bits of the tridiagonal recurrences
        np.testing.assert_allclose(out[key], ref[key], rtol=1e-9, atol=0, err_msg=key)
