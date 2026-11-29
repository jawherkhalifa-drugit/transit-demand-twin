"""Feature tensors shared by the forecasting models.

Forecasting set-up (day-ahead): at midnight of day D we forecast all 96 slots of day D
for every stop, using the history up to midnight plus covariates that are known in
advance (calendar, weather forecast, scheduled events).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .data import DemandData

WEEK = 7 * 96


@dataclass
class Tensors:
    y: np.ndarray  # (T, N) raw boardings
    ys: np.ndarray  # (T, N) scaled boardings
    scale: np.ndarray  # (N,)
    enc: np.ndarray  # (T, N, C_enc) encoder (history) features
    dec: np.ndarray  # (T, N, C_dec) decoder (known-future) features
    S: int

    @property
    def T(self) -> int:
        return self.y.shape[0]

    @property
    def N(self) -> int:
        return self.y.shape[1]


def build_tensors(data: DemandData, cfg: Config) -> Tensors:
    D, S, N = data.y.shape
    T = D * S
    y = data.y.reshape(T, N)
    scale = y[: cfg.train_days * S].mean(0) + 1.0
    ys = (y / scale).astype(np.float32)

    tod = np.tile(np.arange(S), D)
    sin, cos = np.sin(2 * np.pi * tod / S), np.cos(2 * np.pi * tod / S)
    per_day = lambda col: np.repeat(data.days[col].values.astype(np.float32), S)
    offday = per_day("offday")

    enc = np.stack([ys, *(np.broadcast_to(v[:, None], (T, N)) for v in (sin, cos, offday))], -1)

    dow = np.repeat(data.days["dow"].values, S)
    dow_oh = np.eye(7, dtype=np.float32)[dow]
    temp = per_day("temp")
    temp_z = (temp - temp[: cfg.train_days * S].mean()) / temp[: cfg.train_days * S].std()
    common = np.column_stack([
        sin, cos, dow_oh, per_day("holiday"), per_day("ramadan"),
        per_day("school_vac"), per_day("rain"), temp_z,
    ]).astype(np.float32)

    lag_week = np.zeros_like(ys)
    lag_week[WEEK:] = ys[:-WEEK]
    lag_day = np.zeros_like(ys)
    lag_day[S:] = ys[:-S]
    node = np.stack([data.event.reshape(T, N), lag_week, lag_day], -1)
    dec = np.concatenate([np.broadcast_to(common[:, None, :], (T, N, common.shape[1])), node], -1)
    return Tensors(y=y, ys=ys, scale=scale.astype(np.float32), enc=enc.astype(np.float32),
                   dec=dec.astype(np.float32), S=S)


def split_origins(cfg: Config) -> dict[str, np.ndarray]:
    """Forecast origins (index of the first forecast slot) for each split."""
    S = cfg.slots_per_day
    train_end = cfg.train_days * S
    val_end = (cfg.train_days + cfg.val_days) * S
    return {
        "train": np.arange(WEEK, train_end - S + 1, cfg.train_stride),
        "val": np.arange(train_end, val_end, S),
        "test": np.arange(val_end, cfg.n_days * S, S),
    }


def service_mask(cfg: Config) -> np.ndarray:
    m = np.zeros(cfg.slots_per_day, dtype=bool)
    m[cfg.service_start_slot:] = True
    return m
