"""Timetable policies. Every policy gets the same daily trip budget per line, so the
comparison is about *where* the buses are placed, not how many there are."""
from __future__ import annotations

import numpy as np

from ..config import Config
from .od import expected_link_loads


def service_hours(cfg: Config) -> np.ndarray:
    first = cfg.service_start_slot * 24 // cfg.slots_per_day
    return np.arange(first, 24)


def daily_budget(cfg: Config) -> int:
    return int(round(len(service_hours(cfg)) * 60 / cfg.base_headway_min))


def allocate(weights: np.ndarray, budget: int, min_per_hour: int, max_per_hour: int) -> np.ndarray:
    """Integer trips per service hour summing to ``budget``.

    Starts from a frequency floor (max headway) and hands out the remaining trips one at
    a time to the hour with the highest weight per already-assigned trip (D'Hondt rule),
    so the result is proportional to the weights while respecting a fleet-feasibility cap.
    """
    w = np.maximum(np.asarray(weights, float), 0) + 1e-9
    counts = np.full(len(w), min_per_hour, dtype=int)
    assert budget >= counts.sum(), "budget smaller than the minimum service level"
    for _ in range(budget - counts.sum()):
        priority = np.where(counts < max_per_hour, w / (counts + 1), -np.inf)
        if np.isinf(priority).all():
            break
        counts[int(np.argmax(priority))] += 1
    return counts


def departures(counts: np.ndarray, hours: np.ndarray) -> list[float]:
    """Evenly spaced departure times (minutes after midnight) inside each hour."""
    deps = []
    for h, c in zip(hours, counts):
        deps.extend(h * 60 + (k + 0.5) * 60 / c for k in range(c))
    return sorted(deps)


def uniform_schedule(cfg: Config, max_per_hour: int) -> list[float]:
    hours = service_hours(cfg)
    return departures(allocate(np.ones(len(hours)), daily_budget(cfg), cfg.min_trips_per_hour,
                               max_per_hour), hours)


def static_peak_schedule(cfg: Config, offday: bool, max_per_hour: int) -> list[float]:
    """A classic hand-made timetable: more buses in the textbook peak hours."""
    hours = service_hours(cfg)
    w = np.ones(len(hours))
    if not offday:
        w[np.isin(hours, [7, 8, 16, 17, 18])] = 2.0
    w = w / w.sum() * daily_budget(cfg)
    return departures(allocate(w, daily_budget(cfg), cfg.min_trips_per_hour, max_per_hour), hours)


def required_trips(b: np.ndarray, P: np.ndarray, cfg: Config, half_cycle_min: float) -> np.ndarray:
    """Trips per hour needed so that the busiest link stays below the target load factor.

    The inbound leg starts ~half a cycle after the terminal departure, so inbound demand
    is shifted back to the departure hour that will serve it.
    """
    out, inn = expected_link_loads(b, P)
    spm = cfg.slots_per_day // 24
    shift = int(round(half_cycle_min / (60 / spm)))
    inn_shift = np.zeros_like(inn)
    inn_shift[: len(inn) - shift] = inn[shift:]
    hourly_out = out.reshape(24, spm, -1).sum(1).max(-1)
    hourly_in = inn_shift.reshape(24, spm, -1).sum(1).max(-1)
    need = np.maximum(hourly_out, hourly_in) / (cfg.capacity * cfg.target_load_factor)
    return need[service_hours(cfg)]


def forecast_schedule(b_forecast: np.ndarray, P: np.ndarray, cfg: Config, half_cycle_min: float,
                      max_per_hour: int) -> list[float]:
    hours = service_hours(cfg)
    need = required_trips(b_forecast, P, cfg, half_cycle_min)
    return departures(allocate(need, daily_budget(cfg), cfg.min_trips_per_hour, max_per_hour), hours)
