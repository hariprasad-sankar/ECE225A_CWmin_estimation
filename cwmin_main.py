"""CSMA/CA simulation of a Wi-Fi network with one greedy station.

    python cwmin_main.py                    # greedy station with CWmin 2
    python cwmin_main.py --greedy-cwmin 31  # no greedy station, all equal
    python cwmin_main.py --seed 1           # repeatable run
    python cwmin_main.py --no-plot          # only the text output

Every transmission is written to logs.txt. Stations are numbered from 1 in the
output and from 0 in the code.
"""

import argparse
from dataclasses import dataclass, field

import numpy as np

MONITOR_TIME = 10000  # simulated time in ms
NUM_STA = 4
GREEDY_STA = NUM_STA - 1  # the last station is the greedy one

# Backoff is picked from [0, cw-1]
CW_MIN = 31
CW_MIN_GREEDY = 2
CW_MAX = 1023
SLOT_TIME = 1  # ms; a backoff of 5 waits for 5 ms of idle channel

MAX_RETRANSMISSION = 4  # times a packet is sent again before it is dropped
TX_TIME_PER_100_BYTES = 0.5  # ms


@dataclass
class Station:
    cw_min: int
    packet_len: int = 0  # bytes; there is always a packet to send
    backoff: int = 0
    collisions: int = 0  # of the current packet
    packets_sent: int = 0
    packets_dropped: int = 0
    bytes_sent: int = 0
    picked: int = 0  # the current backoff before it counted down
    observed: list = field(default_factory=list)  # backoffs that ended in a transmission
    num_collided: int = 0  # transmissions that collided

    def new_packet(self, rng):
        self.packet_len = 100 * int(rng.integers(1, 11))
        self.collisions = 0

    def new_backoff(self, rng):
        """The window doubles with every collision of the packet."""
        cw = min(2**self.collisions * self.cw_min, CW_MAX)
        self.backoff = self.picked = int(rng.integers(cw))


@dataclass
class Result:
    stations: list
    idle_time: float = 0
    success_time: float = 0
    collision_time: float = 0
    num_collisions: int = 0
    log: list = field(default_factory=list)

    @property
    def elapsed(self):
        return self.idle_time + self.success_time + self.collision_time

    @property
    def throughput(self):
        """Throughput of each station in kbps (bits per ms)."""
        return np.array([s.bytes_sent for s in self.stations]) * 8 / self.elapsed


def find_next_tx(stations):
    """Count down all backoffs until at least one reaches 0.

    Returns the stations that transmit now (more than one is a collision) and
    the number of idle slots before that. Backoffs are frozen while the channel
    is busy, so this is the only place where they count down.
    """
    idle_slots = min(s.backoff for s in stations)
    for s in stations:
        s.backoff -= idle_slots
    return [i for i, s in enumerate(stations) if s.backoff == 0], idle_slots


def simulate(cw_mins, rng, monitor_time=MONITOR_TIME):
    """Simulate stations with the given CWmin values for monitor_time ms."""
    stations = [Station(cw) for cw in cw_mins]
    for s in stations:
        s.new_packet(rng)
        s.new_backoff(rng)

    res = Result(stations)
    while res.elapsed < monitor_time:
        active, idle_slots = find_next_tx(stations)
        idle = idle_slots * SLOT_TIME
        res.idle_time += idle
        for i in active:
            stations[i].observed.append(stations[i].picked)

        # The channel is busy until the longest active packet is over
        tx_time = max(stations[i].packet_len for i in active) / 100 * TX_TIME_PER_100_BYTES

        if len(active) == 1:
            s = stations[active[0]]
            res.success_time += tx_time
            event = f"Tx {active[0] + 1} sent {s.packet_len} bytes"
            s.bytes_sent += s.packet_len
            s.packets_sent += 1
            s.new_packet(rng)
        else:
            res.collision_time += tx_time
            res.num_collisions += 1
            event = f"collision between Tx {[i + 1 for i in active]}"
            for i in active:
                s = stations[i]
                s.collisions += 1
                s.num_collided += 1
                if s.collisions > MAX_RETRANSMISSION:
                    s.packets_dropped += 1
                    s.new_packet(rng)

        # Only the stations that transmitted pick a new backoff
        for i in active:
            stations[i].new_backoff(rng)

        res.log.append(f"Idle {idle:g} ms, {event}, time left {monitor_time - res.elapsed:g} ms")
    return res


def summary(res):
    lines = [
        f"Elapsed {res.elapsed:g} ms: idle {res.idle_time:g}, successful {res.success_time:g}, "
        f"collisions {res.collision_time:g} ({res.num_collisions} collisions)"
    ]
    for i, (s, kbps) in enumerate(zip(res.stations, res.throughput), start=1):
        lines.append(
            f"STA {i}: CWmin {s.cw_min}, {s.packets_sent} packets sent, "
            f"{s.packets_dropped} dropped, {kbps:.1f} kbps"
        )
    return "\n".join(lines)


def plot_throughput(res):
    import matplotlib.pyplot as plt

    kbps = res.throughput
    share = 100 * kbps[GREEDY_STA] / kbps.sum()
    fig, ax = plt.subplots()
    colors = ["tab:red" if i == GREEDY_STA else "tab:blue" for i in range(len(kbps))]
    bars = ax.bar([f"STA {i + 1}\nCWmin {s.cw_min}" for i, s in enumerate(res.stations)], kbps, color=colors)
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylabel("Throughput (kbps)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_title(f"STA {GREEDY_STA + 1} gets {share:.1f}% of the throughput")
    return fig


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main():
    parser = argparse.ArgumentParser(description="CSMA/CA simulation with a greedy station")
    parser.add_argument("--greedy-cwmin", type=positive_int, default=CW_MIN_GREEDY,
                        help=f"CWmin of station {GREEDY_STA + 1} (default {CW_MIN_GREEDY})")
    parser.add_argument("--seed", type=int, help="random seed, for repeatable runs")
    parser.add_argument("--no-plot", action="store_true", help="do not show the throughput graph")
    args = parser.parse_args()

    cw_mins = [CW_MIN] * NUM_STA
    cw_mins[GREEDY_STA] = args.greedy_cwmin
    res = simulate(cw_mins, np.random.default_rng(args.seed))

    print(summary(res))
    with open("logs.txt", "w") as f:
        f.write("\n".join(res.log) + "\n\n" + summary(res) + "\n")

    if not args.no_plot:
        import matplotlib.pyplot as plt

        plot_throughput(res)
        plt.show()


if __name__ == "__main__":
    main()
