import time

from giantlayers.atmos import timing
from giantlayers.atmos.timing import phase


def test_nested_phases_are_exclusive_and_sum_to_total():
    timing.start_iteration()
    t0 = time.perf_counter()
    with phase("outer"):
        time.sleep(0.02)
        with phase("inner"):
            time.sleep(0.03)
        with phase("inner"):
            time.sleep(0.01)
    time.sleep(0.01)
    tot = timing.end_iteration()
    wall = time.perf_counter() - t0
    assert set(tot) == {"outer", "inner", "other"}
    assert 0.035 < tot["inner"] < 0.1
    assert 0.015 < tot["outer"] < 0.06
    assert abs(sum(tot.values()) - wall) < 0.005
    assert timing.reset() == {}


def test_start_iteration_recovers_from_an_open_phase():
    timing.start_iteration()
    try:
        with phase("boom"):
            raise ValueError
    except ValueError:
        pass
    timing._stack.append(["left-open", time.perf_counter(), 0.0])
    timing.start_iteration()
    assert timing.end_iteration().keys() == {"other"}
    assert "s" in timing.format_phases({"a": 1.0, "b": 2.0})
