"""Estimate the CWmin of a station from the backoffs that the AP observed.

The histogram of the observed backoffs is compared with the backoff PMF that
every candidate CWmin would give. The closest candidate is the estimate.
Equation numbers are those of the project report.

    python cwmin_estimation.py                    # estimate all four stations
    python cwmin_estimation.py --greedy-cwmin 16  # less greedy station
    python cwmin_estimation.py --time 60000       # monitor for 60 s
    python cwmin_estimation.py --sweep            # accuracy for CWmin 2 to 31, as a plot
    python cwmin_estimation.py --compare          # the three distance measures, as a plot

The AP is assumed to know every backoff, also those of packets that collided.
Candidates end at the standard CWmin, so an estimate of 31 means "not greedy".
"""

import argparse
from functools import lru_cache

import numpy as np

from cwmin_main import (
    CW_MAX,
    CW_MIN,
    CW_MIN_GREEDY,
    GREEDY_STA,
    MAX_RETRANSMISSION,
    MONITOR_TIME,
    NUM_STA,
    positive_int,
    simulate,
)

CANDIDATES = range(2, CW_MIN + 1)
NUM_BINS = CW_MAX  # backoffs are 0 to CW_MAX - 1

# A station is greedy if its estimate is below this
GREEDY_BELOW = 0.8 * CW_MIN
MIN_SAMPLES = 75  # fewer backoffs than this are not judged


def windows(w):
    """Contention window after 0, 1, ... collisions of a packet."""
    return np.minimum(2 ** np.arange(MAX_RETRANSMISSION + 1) * w, CW_MAX)


def observed_pmf(backoffs):
    """Share of every backoff value among the observed ones, eq. 3."""
    return np.bincount(backoffs, minlength=NUM_BINS) / len(backoffs)


def expected_pmf(w, p):
    """Backoff PMF for CWmin w and collision probability p, eq. 7.

    A packet reaches its i-th retransmission with probability p^i, so the
    uniform distributions of the windows are mixed with these weights.
    """
    weights = p ** np.arange(MAX_RETRANSMISSION + 1.0)
    weights /= weights.sum()
    pmf = np.zeros(NUM_BINS)
    for weight, cw in zip(weights, windows(w)):
        pmf[:cw] += weight / cw
    return pmf


@lru_cache(maxsize=None)
def bianchi_collision_probability(w, num_sta=NUM_STA):
    """Collision probability of a station with CWmin w among normal ones, eq. 12.

    tau is the probability to transmit in a slot. It is written as a sum over
    the retransmissions, as packets are dropped after the last one.
    """

    def tau(p, w):
        reach = p ** np.arange(MAX_RETRANSMISSION + 1.0)
        return reach.sum() / (reach * (windows(w) + 1) / 2).sum()

    p_sta = p_normal = 0.1
    for _ in range(200):
        t_sta, t_normal = tau(p_sta, w), tau(p_normal, CW_MIN)
        p_sta = (p_sta + 1 - (1 - t_normal) ** (num_sta - 1)) / 2
        p_normal = (p_normal + 1 - (1 - t_normal) ** (num_sta - 2) * (1 - t_sta)) / 2
    return p_sta


def jensen_shannon(p, q):
    """Jensen-Shannon divergence, eq. 1."""
    m = (p + q) / 2

    def kl(a):
        i = a > 0
        return np.sum(a[i] * np.log2(a[i] / m[i]))

    return (kl(p) + kl(q)) / 2


def bhattacharyya(p, q):
    """1 - eq. 18, so that a smaller value is a closer match."""
    return 1 - np.sum(np.sqrt(p * q))


def kolmogorov_smirnov(p, q):
    """Largest difference between the two CDFs, eq. 19."""
    return np.max(np.abs(np.cumsum(p) - np.cumsum(q)))


def estimate_cwmin(backoffs, p=None, distance=jensen_shannon):
    """CWmin whose expected PMF is closest to the observed backoffs.

    p is the measured collision probability of the station. Without it, the
    one of Bianchi's model is used for every candidate.
    """
    observed = observed_pmf(backoffs)
    distances = [
        distance(observed, expected_pmf(w, bianchi_collision_probability(w) if p is None else p))
        for w in CANDIDATES
    ]
    return CANDIDATES[int(np.argmin(distances))]


DISTANCES = {
    "Jensen-Shannon": jensen_shannon,
    "Bhattacharyya": bhattacharyya,
    "Kolmogorov-Smirnov": kolmogorov_smirnov,
}
COMPARE_TIMES = (500, 1000, 2000, 5000, 10000)  # ms


def judge(backoffs):
    """Estimated CWmin and verdict of one station."""
    if len(backoffs) < MIN_SAMPLES:
        return None, "too few samples"
    estimate = estimate_cwmin(backoffs)
    return estimate, "greedy" if estimate < GREEDY_BELOW else "normal"


def run_network(greedy_cwmin, seed=None, monitor_time=MONITOR_TIME):
    cw_mins = [CW_MIN] * NUM_STA
    cw_mins[GREEDY_STA] = greedy_cwmin
    return simulate(cw_mins, np.random.default_rng(seed), monitor_time).stations


def sweep(monitor_time, num_seeds=20):
    """Estimates of the greedy station, one row per CWmin and one column per seed."""
    return np.array([
        [estimate_cwmin(run_network(w, seed, monitor_time)[GREEDY_STA].observed)
         for seed in range(num_seeds)]
        for w in CANDIDATES
    ])


def plot_sweep(estimates, monitor_time):
    import matplotlib.pyplot as plt

    true = np.array(CANDIDATES)
    mean = estimates.mean(axis=1)
    exact = 100 * np.mean(estimates == true[:, None])
    worst = np.abs(estimates - true[:, None]).max()

    fig, ax = plt.subplots()
    ax.plot(true, true, color="gray", lw=1, label="Exact")
    spread = [mean - estimates.min(axis=1), estimates.max(axis=1) - mean]
    ax.errorbar(true, mean, yerr=spread, fmt="o", ms=4, capsize=3, label="Mean and range of the estimates")
    ax.axhline(GREEDY_BELOW, color="tab:red", ls="--", lw=1, label="Greedy below this line")
    ax.set_xlabel("True CWmin of STA 4 (others 31)")
    ax.set_ylabel("Estimated CWmin")
    ax.set_title(f"The estimate is exact in {exact:.1f}% of runs, off by at most {worst}\n"
                 f"({estimates.shape[1]} runs of {monitor_time / 1000:g} s per CWmin)")
    ax.grid(alpha=0.3)
    ax.legend()
    return fig


def compare(num_seeds=40):
    """Share of exact estimates in %, by distance measure, monitor time and CWmin.

    All measures judge the same runs. A station without any backoff counts as
    not exact.
    """
    exact = np.zeros((len(DISTANCES), len(COMPARE_TIMES), len(CANDIDATES)))
    for t, monitor_time in enumerate(COMPARE_TIMES):
        for c, w in enumerate(CANDIDATES):
            for seed in range(num_seeds):
                backoffs = run_network(w, seed, monitor_time)[GREEDY_STA].observed
                for d, distance in enumerate(DISTANCES.values()):
                    if backoffs:
                        exact[d, t, c] += estimate_cwmin(backoffs, distance=distance) == w
    return 100 * exact / num_seeds


def plot_compare(exact, num_seeds=40):
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    seconds = np.array(COMPARE_TIMES) / 1000
    for d, (name, style) in enumerate(zip(DISTANCES, ("o-", "s--", "^-"))):
        left.plot(seconds, exact[d].mean(axis=1), style, label=name)
        right.plot(CANDIDATES, exact[d, -1], style, ms=4, label=name)
    left.set_xscale("log")
    left.set_xticks(seconds, [f"{s:g}" for s in seconds])
    left.minorticks_off()
    left.set_xlabel("Monitor time (s)")
    left.set_ylabel("Exact estimates (%)")
    left.set_title("All CWmin from 2 to 31")
    left.set_ylim(0, 104)
    left.legend()
    right.set_xlabel("True CWmin of STA 4 (others 31)")
    right.set_title(f"Monitor time {seconds[-1]:g} s")
    final = ", ".join(f"{name} {exact[d, -1].mean():.1f}%" for d, name in enumerate(DISTANCES))
    for ax in (left, right):
        ax.grid(alpha=0.3)
    fig.suptitle(f"Exact after {seconds[-1]:g} s: {final}\n({num_seeds} runs per point and CWmin)")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Estimate the CWmin of every station")
    parser.add_argument("--greedy-cwmin", type=positive_int, default=CW_MIN_GREEDY,
                        help=f"CWmin of station {GREEDY_STA + 1} (default {CW_MIN_GREEDY})")
    parser.add_argument("--time", type=positive_int, default=MONITOR_TIME,
                        help=f"monitor time in ms (default {MONITOR_TIME})")
    parser.add_argument("--seed", type=int, help="random seed, for repeatable runs")
    parser.add_argument("--sweep", action="store_true",
                        help="measure the accuracy and save it as cwmin_estimation.png")
    parser.add_argument("--compare", action="store_true",
                        help="compare the distance measures and save it as cwmin_comparison.png")
    args = parser.parse_args()

    if args.compare:
        exact = compare()
        print("Exact estimates in % after " + ", ".join(f"{t / 1000:g}" for t in COMPARE_TIMES) + " s")
        for name, row in zip(DISTANCES, exact.mean(axis=2)):
            print(f"{name}: " + ", ".join(f"{x:.1f}" for x in row))
        plot_compare(exact).savefig("cwmin_comparison.png", dpi=150)
        return

    if args.sweep:
        estimates = sweep(args.time)
        errors = estimates - np.array(CANDIDATES)[:, None]
        print(f"Exact in {100 * np.mean(errors == 0):.1f}% of {errors.size} runs, "
              f"off by at most {np.abs(errors).max()}")
        plot_sweep(estimates, args.time).savefig("cwmin_estimation.png", dpi=150)
        return

    for i, s in enumerate(run_network(args.greedy_cwmin, args.seed, args.time), start=1):
        estimate, verdict = judge(s.observed)
        print(f"STA {i}: CWmin {s.cw_min}, estimated {estimate or '-'} "
              f"from {len(s.observed)} backoffs: {verdict}")


if __name__ == "__main__":
    main()
