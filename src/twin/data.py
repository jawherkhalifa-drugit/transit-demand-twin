"""Passenger demand data.

The default source is a *synthetic* but realistic generator (so the project runs
offline and the simulation knows the true origin-destination behaviour). It models:

* stop-type specific daily profiles (residential morning peaks, business evening peaks,
  university lecture peaks),
* weekends and public holidays (Tunisian calendar for 2025),
* Ramadan (earlier evening peak + late-night demand after iftar),
* school vacations, rain, heat and a persistent city-wide daily factor,
* stadium events causing late-evening surges that spill over to neighbouring stops,
* spatially correlated, over-dispersed (negative binomial) noise.

``load_csv_demand`` lets you plug in real boardings data instead
(columns: ``timestamp, stop_id, boardings``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .city import City
from .config import Config

HOLIDAYS_2025 = [
    "2025-01-01", "2025-01-14", "2025-03-20", "2025-03-31", "2025-04-01",
    "2025-04-09", "2025-05-01", "2025-06-06", "2025-06-07",
]
RAMADAN_2025 = ("2025-03-01", "2025-03-30")
SCHOOL_VACATION_2025 = [("2025-02-01", "2025-02-09"), ("2025-03-16", "2025-03-30")]

KIND_BASE = {
    "residential": 9.0, "mixed": 9.0, "business": 10.0,
    "cbd": 16.0, "university": 14.0, "stadium": 2.0,
}


@dataclass
class DemandData:
    y: np.ndarray  # (days, slots, nodes) boardings per 15 min
    days: pd.DataFrame  # per-day covariates
    event: np.ndarray  # (days, slots, nodes) known-in-advance event indicator
    events: list[dict]

    @property
    def n_days(self) -> int:
        return self.y.shape[0]

    @property
    def n_nodes(self) -> int:
        return self.y.shape[2]


def _g(h, mu, s):
    return np.exp(-0.5 * ((h - mu) / s) ** 2)


def daily_profile(kind: str, h: np.ndarray, offday: bool, ramadan: bool) -> np.ndarray:
    """Relative boarding intensity by hour of day for one stop type."""
    if offday:
        if kind == "cbd":
            p = 0.6 * _g(h, 15, 3) + 0.45 * _g(h, 20, 2)
        elif kind == "residential":
            p = 0.45 * _g(h, 11, 2.5) + 0.3 * _g(h, 17, 3)
        elif kind == "university":
            p = 0.15 * _g(h, 13, 3)
        elif kind == "stadium":
            p = 0.15 * _g(h, 15, 4)
        else:
            p = 0.45 * _g(h, 13, 3) + 0.3 * _g(h, 19, 2.5)
    else:
        am, pm = (8.5, 15.25) if ramadan else (7.75, 17.5)
        if kind == "residential":
            p = 1.0 * _g(h, am, 0.9) + 0.35 * _g(h, pm, 1.5) + 0.2 * _g(h, 12.5, 2.5)
        elif kind == "mixed":
            p = 0.6 * _g(h, am + 0.25, 1.0) + 0.6 * _g(h, pm, 1.2) + 0.3 * _g(h, 13, 2)
        elif kind == "business":
            p = 0.25 * _g(h, am + 0.25, 1.0) + 1.0 * _g(h, pm, 1.1) + 0.4 * _g(h, 12.75, 1.2)
        elif kind == "cbd":
            p = 0.35 * _g(h, am + 0.25, 1.0) + 1.0 * _g(h, pm, 1.1) + 0.5 * _g(h, 12.75, 1.5)
        elif kind == "university":
            p = 0.3 * _g(h, am + 0.75, 1.0) + 0.7 * _g(h, 12.5, 1.5) + 0.9 * _g(h, 16.5, 1.3)
        else:  # stadium
            p = 0.1 * _g(h, 13, 4)
        if ramadan and kind != "university":
            p = p + 0.35 * _g(h, 22, 1.2)
    p = p + 0.06
    service = (h >= 5) & (h < 24)
    return p * service


def _in_ranges(days: pd.DatetimeIndex, ranges) -> np.ndarray:
    out = np.zeros(len(days), dtype=bool)
    for a, b in ranges:
        out |= (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
    return out


def generate_demand(city: City, cfg: Config) -> DemandData:
    rng = np.random.default_rng(cfg.seed)
    D, S, N = cfg.n_days, cfg.slots_per_day, city.n
    days = pd.date_range(cfg.start_date, periods=D, freq="D")
    dow = days.day_of_week.values
    holiday = days.isin(pd.to_datetime(HOLIDAYS_2025))
    ramadan = _in_ranges(days, [RAMADAN_2025])
    school_vac = _in_ranges(days, SCHOOL_VACATION_2025)

    # weather: persistent rain (Markov chain) and a seasonal temperature
    rain = np.zeros(D)
    state = False
    for d in range(D):
        state = rng.random() < (0.55 if state else 0.18)
        rain[d] = rng.uniform(0.3, 1.0) if state else 0.0
    doy = days.day_of_year.values
    temp = 18 - 7 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 2.5, D)
    temp = temp + 3.0 * (doy > 110)  # warm spells in late spring
    hot = np.clip((temp - 27) / 6, 0, 1)

    # persistent city-wide factor (economy, tourism, ...)
    f = np.zeros(D)
    for d in range(1, D):
        f[d] = 0.8 * f[d - 1] + rng.normal(0, 0.05)

    hours = np.arange(S) / (S / 24) + 12 / S  # slot centres
    kinds = city.kinds
    node_mult = rng.lognormal(0, 0.2, N)
    base = np.array([KIND_BASE[k] for k in kinds]) * node_mult * cfg.demand_scale
    base *= np.array([1 + 0.5 * (len(s.lines) - 1) for s in city.stops])

    # graph smoother for spatially correlated noise
    w = city.adjacency() + np.eye(N)
    w = w / w.sum(1, keepdims=True)

    lam = np.zeros((D, S, N))
    event = np.zeros((D, S, N))
    events: list[dict] = []
    stadium = next(s.id for s in city.stops if s.kind == "stadium")
    stadium_line = city.line_of(city.stops[stadium].lines[0])
    pos = stadium_line.stops.index(stadium)
    neighbours = [stadium_line.stops[p] for p in (pos - 1, pos + 1) if 0 <= p < len(stadium_line.stops)]

    midday = (hours >= 11) & (hours < 16)
    for d in range(D):
        offday = dow[d] >= 5 or holiday[d]
        mult = np.exp(f[d]) * (1 + 0.12 * rain[d])
        if offday:
            mult *= 1 - 0.25 * rain[d]
        for n, k in enumerate(kinds):
            p = daily_profile(k, hours, offday, ramadan[d])
            p = p * (1 - 0.15 * hot[d] * midday)
            if school_vac[d]:
                p = p * (0.25 if k == "university" else 0.9)
            lam[d, :, n] = base[n] * p * mult
        # spatially correlated multiplicative noise
        eps = rng.normal(0, 0.12, (S, N)) @ w.T
        lam[d] *= np.exp(eps)

        # stadium events (more likely on off-days, never in Ramadan)
        if not ramadan[d] and rng.random() < (0.4 if offday else 0.12):
            end = int(rng.integers(84, 92))  # 21:00 - 23:00
            size = float(rng.uniform(400, 1100))
            shape = np.array([0.4, 0.3, 0.2, 0.1])
            sl = slice(end, min(end + 4, S))
            lam[d, sl, stadium] += size * shape[: sl.stop - sl.start]
            for nb in neighbours:
                lam[d, sl, nb] += 0.15 * size * shape[: sl.stop - sl.start]
            event[d, max(end - 1, 0): min(end + 5, S), stadium] = 1.0
            for nb in neighbours:
                event[d, max(end - 1, 0): min(end + 5, S), nb] = 0.5
            events.append({"day": d, "date": str(days[d].date()), "end_slot": end, "size": size})

    r = 10.0  # negative-binomial dispersion
    lam = np.maximum(lam, 1e-6)
    y = rng.poisson(rng.gamma(r, lam / r)).astype(np.float32)

    cov = pd.DataFrame({
        "date": days, "dow": dow, "holiday": holiday.astype(float),
        "ramadan": ramadan.astype(float), "school_vac": school_vac.astype(float),
        "rain": rain, "temp": temp,
    })
    cov["offday"] = ((cov["dow"] >= 5) | (cov["holiday"] > 0)).astype(float)
    return DemandData(y=y, days=cov, event=event.astype(np.float32), events=events)


def load_csv_demand(path: str, stop_ids: list, start_date: str, n_days: int,
                    slots_per_day: int = 96) -> np.ndarray:
    """Load real boardings from a CSV with columns ``timestamp, stop_id, boardings`` and
    aggregate them into the (days, slots, nodes) tensor used by the pipeline.
    Covariates (weather, holidays) then need to be joined by the user."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    freq = f"{24 * 60 // slots_per_day}min"
    df["slot_ts"] = df["timestamp"].dt.floor(freq)
    idx = pd.date_range(start_date, periods=n_days * slots_per_day, freq=freq)
    table = (df.pivot_table(index="slot_ts", columns="stop_id", values="boardings", aggfunc="sum")
               .reindex(index=idx, columns=stop_ids).fillna(0.0))
    return table.values.reshape(n_days, slots_per_day, len(stop_ids)).astype(np.float32)
