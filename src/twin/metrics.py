"""Forecast evaluation metrics."""
from __future__ import annotations

import numpy as np


def forecast_metrics(pred: np.ndarray, actual: np.ndarray, quantiles, slot_mask: np.ndarray,
                     peak_mask: np.ndarray | None = None) -> dict:
    """pred (days, H, N, Q), actual (days, H, N); metrics on service-hour slots."""
    q = list(quantiles)
    mid = q.index(0.5)
    p = pred[:, slot_mask]
    a = actual[:, slot_mask]
    err = p[..., mid] - a
    diff = a[..., None] - p
    qa = np.array(q)
    pinball = np.maximum(qa * diff, (qa - 1) * diff).mean()
    out = {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
        "WAPE_%": float(100 * np.abs(err).sum() / max(a.sum(), 1e-9)),
        "Pinball": float(pinball),
        f"Coverage{int(round(100 * (q[-1] - q[0])))}_%": float(
            100 * ((a >= p[..., 0]) & (a <= p[..., -1])).mean()),
    }
    if peak_mask is not None:
        pm = peak_mask[:, slot_mask]
        out["Peak_MAE"] = float(np.abs(err)[pm].mean())
    return out
