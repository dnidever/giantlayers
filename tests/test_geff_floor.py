"""The g_rad cap (effective-gravity floor) in hydrostatic equilibrium depends on depth (0.2.1)."""
from types import SimpleNamespace

import numpy as np

from giantlayers.atmos.model import Settings, Atmosphere


def floor(settings, log_tau):
    fake = SimpleNamespace(tau=10.0**np.asarray(log_tau, float), s=settings)
    return Atmosphere._geff_floor(fake, np.ones(len(log_tau)))


def test_default_floor_is_outer_cap_above_and_old_cap_below():
    s = Settings(teff=4000, logg=1.0)
    assert (s.geff_min, s.geff_min_deep, s.geff_split_log_tau) == (0.5, 0.05, 0.0)
    f = floor(s, [-5.0, -2.0, -0.25, 0.0, 0.25, 1.0, 2.0])
    assert np.allclose(f, [0.5, 0.5, 0.5, 0.275, 0.05, 0.05, 0.05])


def test_single_cap_everywhere_reproduces_0_2_0():
    s = Settings(teff=4000, logg=1.0, geff_min_deep=0.5)
    assert np.allclose(floor(s, np.linspace(-5, 2, 71)), 0.5)


def test_sharp_split():
    s = Settings(teff=4000, logg=1.0, geff_split_width=0.0, geff_split_log_tau=1.0)
    assert np.allclose(floor(s, [0.9, 1.0, 1.1]), [0.5, 0.05, 0.05])
