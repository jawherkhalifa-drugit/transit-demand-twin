"""Discrete-event simulation of buses on a line (SimPy).

Each bus does round trips: outbound terminal -> far terminal, layover, inbound back,
layover. Buses come from a limited fleet (a SimPy Store), so if a scheduled departure
finds no bus at the terminal it leaves late. Passengers arrive at stops throughout each
15-minute slot, wait first-in-first-out, and are left behind when the bus is full.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import simpy

from ..city import City, Line
from ..config import Config


@dataclass
class _Queue:
    arr: np.ndarray  # sorted arrival times (min)
    dest: np.ndarray
    head: int = 0
    denied: np.ndarray = None
    wait: np.ndarray = None

    def __post_init__(self):
        self.denied = np.zeros(len(self.arr), dtype=bool)
        self.wait = np.full(len(self.arr), np.nan)


@dataclass
class LineResult:
    line: str
    waits: np.ndarray  # wait of each boarded passenger (min)
    n_passengers: int
    n_denied: int
    n_unserved: int
    trip_max_load: np.ndarray  # max load of each trip leg
    dep_delay: np.ndarray  # departure delay of each trip (min)
    log: list = field(default_factory=list)  # (bus, t_arr, t_dep, stop_id, direction, load)


def generate_passengers(boardings: np.ndarray, P: np.ndarray, rng: np.random.Generator,
                        slot_min: float = 15.0) -> dict:
    """boardings: integer (slots, L). Returns {(pos, dir): (arrivals, destinations)}."""
    S, L = boardings.shape
    buckets = {(i, d): ([], []) for i in range(L) for d in (0, 1)}
    for s in range(S):
        for i in range(L):
            c = int(boardings[s, i])
            if c == 0:
                continue
            arr = s * slot_min + rng.uniform(0, slot_min, c)
            dest = rng.choice(L, size=c, p=P[s, i])
            for d, m in ((0, dest > i), (1, dest < i)):
                buckets[(i, d)][0].append(arr[m])
                buckets[(i, d)][1].append(dest[m])
    out = {}
    for k, (a, b) in buckets.items():
        a = np.concatenate(a) if a else np.zeros(0)
        b = np.concatenate(b) if b else np.zeros(0, dtype=int)
        order = np.argsort(a, kind="stable")
        out[k] = (a[order], b[order].astype(int))
    return out


def link_times(city: City, line: Line, speed_kmh: float) -> np.ndarray:
    xy = city.xy[line.stops]
    return np.linalg.norm(np.diff(xy, axis=0), axis=1) / speed_kmh * 60.0


def cycle_time(city: City, line: Line, cfg: Config, dwell_min: float = 0.5) -> float:
    one_way = link_times(city, line, cfg.speed_kmh).sum() + dwell_min * len(line.stops)
    return 2 * one_way + 2 * cfg.layover_min


def max_trips_per_hour(city: City, line: Line, cfg: Config) -> int:
    return max(cfg.min_trips_per_hour, int(cfg.fleet_per_line * 60 // cycle_time(city, line, cfg)))


def simulate_line_day(city: City, line: Line, passengers: dict, schedule: list[float],
                      cfg: Config, keep_log: bool = False) -> LineResult:
    L = len(line.stops)
    travel = link_times(city, line, cfg.speed_kmh)
    queues = {k: _Queue(a.copy(), d.copy()) for k, (a, d) in passengers.items()}
    env = simpy.Environment()
    depot = simpy.Store(env)
    for b in range(cfg.fleet_per_line):
        depot.put(b)
    trip_loads, delays, log = [], [], []

    def run_trip(bus: int):
        for direction, seq in ((0, list(range(L))), (1, list(range(L - 1, -1, -1)))):
            onboard = np.zeros(L, dtype=int)
            max_load = 0
            for k, pos in enumerate(seq):
                t = env.now
                n_alight = onboard[pos]
                onboard[pos] = 0
                n_board = 0
                if k < L - 1:
                    q = queues[(pos, direction)]
                    arrived = int(np.searchsorted(q.arr, t, side="right"))
                    waiting = arrived - q.head
                    n_board = int(min(cfg.capacity - onboard.sum(), waiting))
                    if n_board > 0:
                        sl = slice(q.head, q.head + n_board)
                        q.wait[sl] = t - q.arr[sl]
                        np.add.at(onboard, q.dest[sl], 1)
                    if waiting > n_board:
                        q.denied[q.head + n_board: arrived] = True
                    q.head += n_board
                load = int(onboard.sum())
                max_load = max(max_load, load)
                if n_board or n_alight:
                    dwell = 0.33 + max(n_board * 2.5, n_alight * 1.5) / 60
                else:
                    dwell = 0.1
                if keep_log:
                    log.append((bus, t, t + dwell, line.stops[pos], direction, load))
                yield env.timeout(dwell)
                if k < L - 1:
                    link = pos if direction == 0 else pos - 1
                    yield env.timeout(travel[link])
            trip_loads.append(max_load)
            yield env.timeout(cfg.layover_min)
        yield depot.put(bus)

    def dispatcher():
        for dep in schedule:
            if dep > env.now:
                yield env.timeout(dep - env.now)
            bus = yield depot.get()
            delays.append(env.now - dep)
            env.process(run_trip(bus))

    env.process(dispatcher())
    env.run(until=24 * 60 + 240)

    waits = np.concatenate([q.wait[~np.isnan(q.wait)] for q in queues.values()])
    n_pax = sum(len(q.arr) for q in queues.values())
    n_denied = int(sum(q.denied.sum() for q in queues.values()))
    return LineResult(line=line.name, waits=waits, n_passengers=n_pax, n_denied=n_denied,
                      n_unserved=n_pax - len(waits), trip_max_load=np.array(trip_loads),
                      dep_delay=np.array(delays), log=log)


def summarise(results: list[LineResult], cfg: Config) -> dict:
    waits = np.concatenate([r.waits for r in results])
    n = sum(r.n_passengers for r in results)
    loads = np.concatenate([r.trip_max_load for r in results]) / cfg.capacity
    delays = np.concatenate([r.dep_delay for r in results])
    return {
        "passengers": int(n),
        "mean_wait_min": float(waits.mean()),
        "p95_wait_min": float(np.percentile(waits, 95)),
        "left_behind_%": float(100 * sum(r.n_denied for r in results) / max(n, 1)),
        "unserved": int(sum(r.n_unserved for r in results)),
        "crowded_trips_%": float(100 * (loads >= 0.95).mean()),
        "mean_peak_load_%": float(100 * loads.mean()),
        "late_departures_%": float(100 * (delays > 1.0).mean()),
        "trips": int(len(delays)),
    }
