"""Checks for the CWmin estimation; run with python -m pytest."""

import numpy as np
import pytest

import cwmin_estimation as est


@pytest.mark.parametrize("w", [2, 16, 31, 100])
@pytest.mark.parametrize("p", [0, 0.2, 1])
def test_expected_pmf_sums_to_one(w, p):
    assert est.expected_pmf(w, p).sum() == pytest.approx(1)


def test_without_collisions_the_pmf_is_uniform():
    pmf = est.expected_pmf(8, 0)
    np.testing.assert_allclose(pmf[:8], 1 / 8)
    assert not pmf[8:].any()


@pytest.mark.parametrize("distance", [est.jensen_shannon, est.bhattacharyya, est.kolmogorov_smirnov])
def test_distance_is_zero_only_for_equal_pmfs(distance):
    p, q = est.expected_pmf(8, 0.1), est.expected_pmf(16, 0.1)
    assert distance(p, p) == pytest.approx(0, abs=1e-9)
    assert distance(p, q) == pytest.approx(distance(q, p))
    assert distance(p, q) > 0.1


def test_bianchi_matches_the_simulated_collisions():
    s = est.run_network(31, 0, 200000)[est.GREEDY_STA]
    measured = s.num_collided / len(s.observed)
    assert est.bianchi_collision_probability(31) == pytest.approx(measured, abs=0.02)


@pytest.mark.parametrize("w", [2, 5, 11, 20, 24])
def test_greedy_station_is_found(w):
    stations = est.run_network(w, 1)
    estimate, verdict = est.judge(stations[est.GREEDY_STA].observed)
    assert abs(estimate - w) <= 1 and verdict == "greedy"


def test_equal_stations_are_normal():
    assert [est.judge(s.observed)[1] for s in est.run_network(31, 1)] == ["normal"] * 4


def test_few_samples_are_not_judged():
    assert est.judge([]) == (None, "too few samples")


def test_window_above_the_standard_is_normal():
    assert est.judge(est.run_network(200, 1, 50000)[est.GREEDY_STA].observed)[1] == "normal"
