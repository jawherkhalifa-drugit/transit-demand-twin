"""End-to-end pipeline: data -> forecasts -> evaluation -> simulation -> report.

    python -m twin.run_all            # full run (~ a few minutes on a laptop CPU)
    python -m twin.run_all --quick    # smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import viz
from .city import build_city
from .config import Config
from .data import generate_demand
from .features import build_tensors, service_mask, split_origins
from .metrics import forecast_metrics
from .models.baselines import run_lightgbm_isolated, seasonal_naive
from .sim import schedulers as sch
from .sim.engine import (cycle_time, generate_passengers, max_trips_per_hour, simulate_line_day,
                         summarise)
from .sim.od import destination_probs, line_boardings

POLICIES = ["Uniform timetable", "Static peak timetable", "Seasonal-naive driven",
            "LightGBM driven", "STGCN driven", "Oracle (perfect forecast)"]
MODEL_FOR_POLICY = {"Seasonal-naive driven": "Seasonal naive", "LightGBM driven": "LightGBM",
                    "STGCN driven": "STGCN"}


def md_table(rows: dict, fmt="{:.2f}") -> str:
    cols = list(next(iter(rows.values())))
    out = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in rows.items():
        out.append(f"| {name} | " + " | ".join(
            fmt.format(r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def run(cfg: Config, animate: bool = True):
    # torch is imported here, not at module level, so the spawned LightGBM worker
    # (which re-imports this module) never loads PyTorch's OpenMP runtime.
    import torch

    from .train import predict, train_stgcn

    t_start = time.time()
    os.makedirs(cfg.out_dir, exist_ok=True)
    fig_dir = os.path.join(cfg.report_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    print("[1/5] Building city and generating demand")
    city = build_city()
    data = generate_demand(city, cfg)
    print(f"  {city.n} stops, {len(city.lines)} lines, {cfg.n_days} days, "
          f"{int(data.y.sum()):,} boardings, {len(data.events)} stadium events")
    viz.plot_city(city, data.y, os.path.join(fig_dir, "city_network.png"))

    print("[2/5] Forecasting")
    t = build_tensors(data, cfg)
    origins = split_origins(cfg)
    test_o = origins["test"]
    S = cfg.slots_per_day
    actual = np.stack([t.y[o: o + S] for o in test_o])  # (days, H, N)
    preds = {"Seasonal naive": seasonal_naive(t.y, test_o, cfg)}
    print("  seasonal naive done")
    preds["LightGBM"] = run_lightgbm_isolated(data, t.y, test_o, cfg)
    print("  LightGBM done")
    model, history = train_stgcn(t, city, cfg)
    preds["STGCN"] = predict(model, t, test_o, cfg)
    torch.save(model.state_dict(), os.path.join(cfg.out_dir, "stgcn.pt"))
    np.savez_compressed(os.path.join(cfg.out_dir, "forecasts.npz"), actual=actual,
                        **{k.replace(" ", "_"): v for k, v in preds.items()})
    viz.plot_training(history, os.path.join(fig_dir, "training_curve.png"))

    print("[3/5] Evaluating forecasts")
    test_days = data.days.iloc[cfg.train_days + cfg.val_days:].reset_index(drop=True)
    smask = service_mask(cfg)
    hours = np.arange(S) / 4
    peak_slot = ((hours >= 7) & (hours < 9)) | ((hours >= 16.5) & (hours < 19))
    peak = (test_days["offday"].values[:, None] == 0) & peak_slot[None, :]
    peak = np.broadcast_to(peak[:, :, None], actual.shape)
    fmetrics = {name: forecast_metrics(p, actual, cfg.quantiles, smask, peak)
                for name, p in preds.items()}
    for name, m in fmetrics.items():
        print(f"  {name:15s} " + "  ".join(f"{k}={v:.2f}" for k, v in m.items()))
    viz.plot_forecast_metrics(fmetrics, os.path.join(fig_dir, "forecast_metrics.png"))
    show = [next(s.id for s in city.stops if s.kind == k) for k in ("residential", "university", "stadium")]
    show.insert(1, next(s.id for s in city.stops if s.name == "Central"))
    viz.plot_forecasts(list(test_days["date"]), actual, preds, city, show,
                       os.path.join(fig_dir, "forecast_examples.png"))

    print("[4/5] Simulating buses")
    qi = list(cfg.quantiles).index(cfg.plan_quantile)
    results = {p: [] for p in POLICIES}
    per_day = {p: {"weekday": [], "offday": []} for p in POLICIES}
    logs = {p: [] for p in POLICIES}
    schedule_example = None
    anim_day = next(d for d in range(cfg.sim_days) if test_days["offday"][d] == 0) \
        if (test_days["offday"][: cfg.sim_days] == 0).any() else 0
    for d in range(min(cfg.sim_days, len(test_o))):
        offday = bool(test_days["offday"][d])
        for li, line in enumerate(city.lines):
            P = destination_probs(city, line, offday)
            rng = np.random.default_rng(cfg.seed * 1000 + d * 10 + li)
            shares = np.array([1 / len(city.stops[s].lines) for s in line.stops])
            b_actual = rng.binomial(actual[d][:, line.stops].astype(int), shares)
            pax = generate_passengers(b_actual, P, rng)
            mph = max_trips_per_hour(city, line, cfg)
            half = cycle_time(city, line, cfg) / 2
            schedules = {
                "Uniform timetable": sch.uniform_schedule(cfg, mph),
                "Static peak timetable": sch.static_peak_schedule(cfg, offday, mph),
                "Oracle (perfect forecast)": sch.forecast_schedule(b_actual.astype(float), P, cfg, half, mph),
            }
            for pol, mname in MODEL_FOR_POLICY.items():
                fb = line_boardings(city, line, preds[mname][d][..., qi])
                schedules[pol] = sch.forecast_schedule(fb, P, cfg, half, mph)
            for pol in POLICIES:
                keep = animate and d == anim_day
                r = simulate_line_day(city, line, pax, schedules[pol], cfg, keep_log=keep)
                results[pol].append(r)
                per_day[pol]["offday" if offday else "weekday"].append(r)
                if keep:
                    logs[pol].extend((line.name, *e) for e in r.log)
            if d == anim_day and li == 1:
                hrs = sch.service_hours(cfg)
                schedule_example = (
                    hrs,
                    {p: np.histogram(np.array(schedules[p]) // 60, bins=np.append(hrs, 24))[0]
                     for p in ["Uniform timetable", "Static peak timetable", "STGCN driven",
                               "Oracle (perfect forecast)"]},
                    b_actual.reshape(24, 4, -1).sum((1, 2))[hrs],
                    f"Line {line.name}, {test_days['date'][d].date()}: trips per hour",
                )
    summary = {p: summarise(results[p], cfg) for p in POLICIES}
    split_summary = {
        kind: {p: summarise(per_day[p][kind], cfg) for p in POLICIES}
        for kind in ("weekday", "offday") if per_day[POLICIES[0]][kind]
    }
    for p, s in summary.items():
        print(f"  {p:27s} wait {s['mean_wait_min']:5.1f} min | p95 {s['p95_wait_min']:5.1f} | "
              f"left behind {s['left_behind_%']:4.1f}% | crowded {s['crowded_trips_%']:4.1f}%")
    viz.plot_sim_results(summary, os.path.join(fig_dir, "simulation_results.png"))
    if schedule_example:
        viz.plot_schedule(*schedule_example[:3], os.path.join(fig_dir, "schedule_example.png"),
                          schedule_example[3])
    if animate:
        print("  rendering animation")
        viz.animate_day(city, {k: logs[k] for k in ("Static peak timetable", "STGCN driven")},
                        cfg.capacity, os.path.join(fig_dir, "simulation.gif"),
                        title=str(test_days["date"][anim_day].date()))

    print("[5/5] Writing report")
    results_json = {
        "config": {k: v for k, v in cfg.__dict__.items() if k != "extra"},
        "forecast_metrics": fmetrics,
        "simulation": summary,
        "simulation_by_daytype": split_summary,
        "training_history": history,
        "events": data.events,
        "runtime_s": time.time() - t_start,
    }
    with open(os.path.join(cfg.report_dir, "results.json"), "w") as f:
        json.dump(results_json, f, indent=2, default=float)
    with open(os.path.join(cfg.report_dir, "results.md"), "w") as f:
        f.write("# Results\n\n")
        f.write(f"Test period: {test_days['date'].iloc[0].date()} to "
                f"{test_days['date'].iloc[-1].date()} ({len(test_o)} days); "
                f"simulated days: {min(cfg.sim_days, len(test_o))}.\n\n")
        f.write("## Forecast accuracy (day-ahead, service hours)\n\n")
        f.write(md_table(fmetrics) + "\n\n")
        f.write(f"## Simulation (all simulated days, planning quantile q={cfg.plan_quantile})\n\n")
        f.write(md_table(summary, "{:.1f}") + "\n\n")
        for kind, tab in split_summary.items():
            f.write(f"### {kind.capitalize()}s only\n\n" + md_table(tab, "{:.1f}") + "\n\n")
    print(f"Done in {time.time() - t_start:.0f}s. See {cfg.report_dir}/results.md")
    return results_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="fast smoke run")
    ap.add_argument("--no-animation", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--sim-days", type=int)
    ap.add_argument("--plan-quantile", type=float, choices=[0.1, 0.5, 0.9])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--report-dir")
    args = ap.parse_args()
    cfg = Config()
    if args.quick:
        cfg.quick()
    for k in ("epochs", "sim_days", "plan_quantile", "seed", "report_dir"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    run(cfg, animate=not args.no_animation)


if __name__ == "__main__":
    main()
