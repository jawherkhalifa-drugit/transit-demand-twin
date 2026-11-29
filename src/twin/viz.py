"""Figures and the animated map view."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

from .city import City  # noqa: E402

KIND_COLORS = {"residential": "#6c8ebf", "mixed": "#9673a6", "business": "#d79b00",
               "cbd": "#b85450", "university": "#2d7d46", "stadium": "#333333"}
POLICY_COLORS = {"Uniform timetable": "#9e9e9e", "Static peak timetable": "#607d8b",
                 "Seasonal-naive driven": "#90caf9", "LightGBM driven": "#42a5f5",
                 "STGCN driven": "#e4572e", "Oracle (perfect forecast)": "#2e7d32"}


def _draw_network(ax, city: City, node_size=None, node_color=None, labels=True):
    for line in city.lines:
        xy = city.xy[line.stops]
        ax.plot(xy[:, 0], xy[:, 1], "-", color=line.color, lw=4, alpha=0.7, zorder=1,
                label=f"Line {line.name}")
    xy = city.xy
    colors = node_color if node_color is not None else [KIND_COLORS[k] for k in city.kinds]
    sizes = node_size if node_size is not None else 40
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c=colors, edgecolor="white", lw=0.8, zorder=3)
    if labels:
        for s in city.stops:
            if s.kind in ("university", "stadium") or s.name == "Central":
                ax.annotate(s.name, (s.x, s.y), xytext=(6, 6), textcoords="offset points",
                            fontsize=9, weight="bold")
    ax.set_aspect("equal")
    ax.set_xlabel("km")
    ax.set_ylabel("km")
    return sc


def plot_city(city: City, y: np.ndarray, path: str):
    fig, ax = plt.subplots(figsize=(7, 7))
    daily = y.sum(1).mean(0)
    _draw_network(ax, city, node_size=20 + 400 * daily / daily.max())
    for k, c in KIND_COLORS.items():
        ax.scatter([], [], c=c, s=50, label=k)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    ax.set_title("Synthetic city network\n(marker size = mean daily boardings)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_forecasts(dates, actual, preds: dict, city: City, stops: list[int], path: str,
                   n_days: int = 7):
    """actual (days, H, N); preds name -> (days, H, N, Q)."""
    fig, axes = plt.subplots(len(stops), 1, figsize=(12, 2.6 * len(stops)), sharex=True)
    H = actual.shape[1]
    t = np.arange(n_days * H) / 4.0
    for ax, s in zip(np.atleast_1d(axes), stops):
        ax.plot(t, actual[:n_days, :, s].ravel(), color="black", lw=1, label="actual")
        st = preds["STGCN"][:n_days, :, s]
        ax.fill_between(t, st[..., 0].ravel(), st[..., -1].ravel(), color="#e4572e", alpha=0.25,
                        label="STGCN 10-90% band")
        ax.plot(t, st[..., 1].ravel(), color="#e4572e", lw=1.2, label="STGCN median")
        ax.plot(t, preds["LightGBM"][:n_days, :, s, 1].ravel(), color="#42a5f5", lw=1, ls="--",
                label="LightGBM median")
        ax.set_title(f"{city.stops[s].name} ({city.stops[s].kind})", fontsize=10, loc="left")
        ax.set_ylabel("boardings / 15 min")
    ticks = np.arange(0, n_days * 24 + 1, 24)
    ax.set_xticks(ticks, [str(dates[i].date()) if i < len(dates) else "" for i in range(len(ticks))],
                  fontsize=8)
    np.atleast_1d(axes)[0].legend(loc="upper right", fontsize=8, ncol=4)
    fig.suptitle("Day-ahead forecasts on the test period")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_forecast_metrics(table: dict, path: str):
    names = list(table)
    keys = ["MAE", "RMSE", "Pinball", "Peak_MAE"]
    fig, axes = plt.subplots(1, len(keys), figsize=(13, 3.2))
    colors = ["#90caf9", "#42a5f5", "#e4572e"]
    for ax, k in zip(axes, keys):
        v = [table[n][k] for n in names]
        ax.bar(names, v, color=colors[: len(names)])
        ax.set_title(k)
        ax.tick_params(axis="x", rotation=20, labelsize=8)
        for i, x in enumerate(v):
            ax.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Forecast error on test days (service hours, lower is better)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sim_results(summary: dict, path: str):
    names = list(summary)
    keys = [("mean_wait_min", "Mean wait (min)"), ("p95_wait_min", "95th pct wait (min)"),
            ("left_behind_%", "Passengers left behind (%)"),
            ("crowded_trips_%", "Crowded trips >95% cap (%)")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, (k, title) in zip(axes, keys):
        v = [summary[n][k] for n in names]
        ax.barh(names, v, color=[POLICY_COLORS.get(n, "#888") for n in names])
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
        for i, x in enumerate(v):
            ax.text(x, i, f" {x:.1f}", va="center", fontsize=8)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle("Simulation: same number of bus trips, different timetables")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_schedule(hours, counts: dict, demand_hourly: np.ndarray, path: str, title: str):
    fig, ax1 = plt.subplots(figsize=(10, 4))
    width = 0.8 / len(counts)
    for i, (name, c) in enumerate(counts.items()):
        ax1.bar(hours + (i - len(counts) / 2 + 0.5) * width, c, width,
                color=POLICY_COLORS.get(name, "#888"), label=name)
    ax1.set_ylabel("trips departing in hour")
    ax1.set_xlabel("hour of day")
    ax2 = ax1.twinx()
    ax2.plot(hours, demand_hourly, "k-o", ms=3, label="actual boardings on line")
    ax2.set_ylabel("boardings / hour")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_training(history: list[dict], path: str):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([h["epoch"] for h in history], [h["train"] for h in history], label="train")
    ax.plot([h["epoch"] for h in history], [h["val"] for h in history], label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("pinball loss (scaled)")
    ax.legend()
    ax.set_title("STGCN training")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def animate_day(city: City, logs: dict, capacity: int, path: str, start_h=6.5, end_h=9.5,
                step_min=1.5, title=""):
    """logs: policy -> list of (bus, t_arr, t_dep, stop_id, direction, load) incl. line name."""
    names = list(logs)
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 6))
    axes = np.atleast_1d(axes)
    xy = city.xy
    tracks = {}
    for name in names:
        per_bus = {}
        for line, bus, ta, td, sid, d, load in logs[name]:
            per_bus.setdefault((line, bus), []).append((ta, td, sid, load))
        tracks[name] = {k: sorted(v) for k, v in per_bus.items()}
    scats, texts = [], []
    for ax, name in zip(axes, names):
        _draw_network(ax, city, labels=False, node_size=15, node_color="#bbbbbb")
        scats.append(ax.scatter([], [], s=[], c=[], cmap="RdYlGn_r", vmin=0, vmax=1,
                                edgecolor="black", zorder=5))
        ax.set_title(name)
        texts.append(ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=11))
    fig.suptitle(title + "  (bus colour = load factor)")

    def position(evts, t):
        for (ta, td, sid, load), nxt in zip(evts, evts[1:] + [None]):
            if ta <= t <= td:
                return xy[sid], load
            if nxt is not None and td < t < nxt[0]:
                f = (t - td) / (nxt[0] - td)
                return (1 - f) * xy[sid] + f * xy[nxt[2]], load
        return None

    times = np.arange(start_h * 60, end_h * 60, step_min)

    def update(frame):
        t = times[frame]
        for sc, txt, name in zip(scats, texts, names):
            pts, loads = [], []
            for evts in tracks[name].values():
                p = position(evts, t)
                if p is not None:
                    pts.append(p[0])
                    loads.append(p[1] / capacity)
            if pts:
                sc.set_offsets(np.array(pts))
                sc.set_array(np.array(loads))
                sc.set_sizes(np.full(len(pts), 90))
            txt.set_text(f"{int(t // 60):02d}:{int(t % 60):02d}  buses on road: {len(pts)}")
        return scats + texts

    anim = animation.FuncAnimation(fig, update, frames=len(times), blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=12))
    plt.close(fig)
