"""Checks for the CSMA/CA simulation; run with python -m pytest."""

import numpy as np
import pytest

import cwmin_main as cw


def run(cw_mins, seed, time=cw.MONITOR_TIME):
    return cw.simulate(cw_mins, np.random.default_rng(seed), time)


def test_backoff_counts_down_to_the_next_transmitter():
    stations = [cw.Station(31, backoff=b) for b in (5, 3, 9)]
    assert cw.find_next_tx(stations) == ([1], 3)
    assert [s.backoff for s in stations] == [2, 0, 6]


def test_equal_backoffs_collide_and_zero_is_valid():
    stations = [cw.Station(31, backoff=b) for b in (0, 4, 0)]
    assert cw.find_next_tx(stations) == ([0, 2], 0)


def test_window_doubles_up_to_the_maximum():
    rng = np.random.default_rng(0)
    for collisions, window in [(0, 31), (1, 62), (4, 496), (6, 1023)]:
        s = cw.Station(31, collisions=collisions)
        draws = []
        for _ in range(20000):
            s.new_backoff(rng)
            draws.append(s.backoff)
        assert min(draws) == 0 and max(draws) == window - 1


def test_packet_is_dropped_after_the_last_retransmission():
    # with a window of 1 slot that cannot grow, two stations always collide
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cw, "CW_MAX", 1)
        res = run([1, 1], 0, 1000)
    assert res.success_time == 0
    assert all(s.packets_dropped == res.num_collisions // 5 for s in res.stations)


@pytest.mark.parametrize("seed", range(5))
def test_time_and_bytes_add_up(seed):
    res = run([31, 31, 31, 2], seed)
    assert cw.MONITOR_TIME <= res.elapsed < cw.MONITOR_TIME + cw.CW_MAX + 5
    assert sum(s.bytes_sent for s in res.stations) / 100 * 0.5 == res.success_time


def test_equal_stations_share_equally():
    res = run([31] * 4, 0, 400000)
    np.testing.assert_allclose(res.throughput / res.throughput.mean(), 1, atol=0.06)


def test_smaller_window_gets_more_throughput():
    greedy = [run([31, 31, 31, w], 0, 40000).throughput[3] for w in (2, 4, 8, 16, 31)]
    assert greedy == sorted(greedy, reverse=True)
