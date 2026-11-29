"""Baselines: seasonal-naive and LightGBM quantile regression."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..data import DemandData
from ..features import WEEK


def seasonal_naive(y: np.ndarray, origins: np.ndarray, cfg: Config) -> np.ndarray:
    """Forecast = same slot one week earlier; quantiles from in-sample residuals per stop.

    y: (T, N) -> (len(origins), H, N, Q)
    """
    S, H = cfg.slots_per_day, cfg.horizon
    train_T = cfg.train_days * S
    resid = y[WEEK:train_T] - y[: train_T - WEEK]
    # residual quantiles relative to the level, so quiet slots get narrow intervals
    level = np.maximum(y[: train_T - WEEK], 1.0)
    rel = resid / level
    rel_q = np.quantile(rel, cfg.quantiles, axis=0)  # (Q, N)
    rel_q[list(cfg.quantiles).index(0.5)] = 0.0
    out = np.zeros((len(origins), H, y.shape[1], len(cfg.quantiles)), dtype=np.float32)
    for i, o in enumerate(origins):
        base = y[o - WEEK: o - WEEK + H]
        for qi in range(len(cfg.quantiles)):
            out[i, :, :, qi] = np.maximum(base + rel_q[qi] * np.maximum(base, 1.0), 0)
    return out


def _lgbm_frame(data: DemandData, y: np.ndarray, targets: np.ndarray, cfg: Config) -> pd.DataFrame:
    """One row per (target slot, stop). Only uses information available at midnight."""
    S = cfg.slots_per_day
    N = y.shape[1]
    day = targets // S
    slot = targets % S
    cov = data.days
    # daily means of the previous day and of the same weekday last week
    daily = y.reshape(-1, S, N).mean(1)  # (D, N)
    rows = {
        "node": np.repeat(np.arange(N)[None, :], len(targets), 0).ravel(),
        "slot": np.repeat(slot, N),
        "dow": np.repeat(cov["dow"].values[day], N),
        "holiday": np.repeat(cov["holiday"].values[day], N),
        "ramadan": np.repeat(cov["ramadan"].values[day], N),
        "school_vac": np.repeat(cov["school_vac"].values[day], N),
        "rain": np.repeat(cov["rain"].values[day], N),
        "temp": np.repeat(cov["temp"].values[day], N),
        "event": data.event.reshape(-1, N)[targets].ravel(),
        "lag_day": y[targets - S].ravel(),
        "lag_week": y[targets - WEEK].ravel(),
        "yday_mean": daily[day - 1].ravel(),
        "lastweek_mean": daily[day - 7].ravel(),
    }
    df = pd.DataFrame(rows)
    df["node"] = df["node"].astype("category")
    return df


def lightgbm_quantiles(data: DemandData, y: np.ndarray, origins: np.ndarray, cfg: Config,
                       verbose: bool = True) -> np.ndarray:
    import lightgbm as lgb  # imported lazily: see run_lightgbm_isolated

    S, H, N = cfg.slots_per_day, cfg.horizon, y.shape[1]
    train_targets = np.arange(WEEK, cfg.train_days * S)
    X = _lgbm_frame(data, y, train_targets, cfg)
    t = y[train_targets].ravel()
    test_targets = (origins[:, None] + np.arange(H)[None, :]).ravel()
    Xt = _lgbm_frame(data, y, test_targets, cfg)
    out = np.zeros((len(origins), H, N, len(cfg.quantiles)), dtype=np.float32)
    for qi, q in enumerate(cfg.quantiles):
        model = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=cfg.lgbm_rounds,
                                  learning_rate=cfg.lgbm_lr, num_leaves=cfg.lgbm_leaves,
                                  min_child_samples=40, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.9, random_state=cfg.seed, verbose=-1)
        model.fit(X, t)
        pred = np.maximum(model.predict(Xt), 0).reshape(len(origins), H, N)
        out[..., qi] = pred
        if verbose:
            print(f"  LightGBM q={q} trained")
    out.sort(axis=-1)  # guard against quantile crossing
    return out


def run_lightgbm_isolated(data: DemandData, y: np.ndarray, origins: np.ndarray, cfg: Config) -> np.ndarray:
    """Run LightGBM in a fresh process.

    PyTorch and LightGBM bundle different OpenMP runtimes; on macOS loading both into one
    process can crash or deadlock. A spawned worker keeps them apart on every platform.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(lightgbm_quantiles, data, y, origins, cfg).result()
