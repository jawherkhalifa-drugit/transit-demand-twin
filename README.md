# Public Transport Demand Twin

**Forecast passenger demand per stop and 15-minute slot with a spatio-temporal graph
neural network, then use a discrete-event simulation of buses on a city map to test
whether forecast-driven scheduling beats fixed timetables.**

![simulation](reports/figures/simulation.gif)

*Morning peak on a weekday in the simulation: a classic static peak timetable (left) vs. the
timetable planned from STGCN forecasts (right). Bus colour = load factor (green = empty, red = full).
Both use exactly the same number of trips.*

---

## 1. Idea

A "digital twin" of a small bus network:

1. **Forecasting side**: predict tomorrow's boardings at every stop, for every 15-minute slot,
   as *quantiles* (10%, 50%, 90%) so the planner can plan for peaks rather than averages.
2. **Simulation side**: a SimPy model of buses running on three lines with a limited fleet,
   vehicle capacity, dwell times and passengers who get left behind when a bus is full.
3. **Experiment**: give every timetable policy *the same daily number of trips* and compare
   waiting time, crowding and left-behind passengers. The only thing that changes is *when*
   the trips run.

## 2. Results (28 test days, 1 million simulated passengers)

### Forecast accuracy (day-ahead, service hours 05:00-24:00)

| Model | MAE | RMSE | WAPE % | Pinball loss | 80% interval coverage | Peak-hour MAE |
|---|---|---|---|---|---|---|
| Seasonal naive (same slot last week) | 6.47 | 11.76 | 50.5 | 2.24 | 77.4 % | 10.57 |
| LightGBM (quantile regression) | **4.50** | 8.06 | **35.1** | 1.43 | 78.1 % | **7.55** |
| STGCN (this project's deep model) | 4.51 | **7.81** | 35.2 | **1.42** | 78.0 % | 7.74 |

### Simulation: same trip budget, different timetables

| Policy | Mean wait | 95th pct wait | Left behind by a full bus | Crowded trips (>95% full) |
|---|---|---|---|---|
| Uniform timetable (bus every 12 min) | 10.1 min | 36.2 min | 8.6 % | 18.0 % |
| Static peak timetable (more buses 7-9h, 16-19h) | 7.2 min | 14.7 min | 4.1 % | 11.6 % |
| Seasonal-naive driven | 6.5 min | 15.6 min | 2.2 % | 7.9 % |
| LightGBM driven | 6.3 min | 15.0 min | 1.7 % | 6.9 % |
| **STGCN driven** | **6.3 min** | 15.2 min | 1.8 % | 6.9 % |
| Oracle (planned on the true demand) | 6.3 min | 15.3 min | 1.7 % | 6.7 % |

![simulation results](reports/figures/simulation_results.png)

**Findings**

* **Forecast-driven scheduling clearly beats fixed timetables.** With the same number of
  trips, the STGCN-driven timetable cuts the mean wait by 38 % vs. the uniform timetable and
  by 12 % vs. a hand-made peak timetable, and halves the share of passengers left behind
  (4.1 % → 1.8 %). On weekdays alone, left-behind passengers drop from 5.6 % to 2.3 %.
* **Even a crude forecast captures most of the gain.** Seasonal-naive planning already gets
  most of the way; the better models close the remaining gap to the oracle. Scheduling only
  needs the *shape* of hourly demand, and the fleet cap limits how much extra service can go
  into the peak, so differences in 15-minute accuracy shrink once aggregated into hourly trip
  counts.
* **STGCN vs. LightGBM is a tie** on this data (slightly better RMSE/pinball for STGCN,
  slightly better MAE/peak MAE for LightGBM). A well-engineered gradient-boosting baseline is
  very hard to beat on a 37-node graph with 3 months of training data. This matches findings in
  the forecasting literature and is an honest result worth discussing.
* **Rare events stay hard.** Stadium surges (about 17 in the training period) are only partly
  learned by either model, even though the event schedule is given as an input.
* The 95th-percentile wait is slightly higher for forecast-driven plans than for the static peak
  timetable, because quiet hours get fewer buses (up to a 20-minute headway). This is a
  real trade-off a planner would have to set (`min_trips_per_hour`).

Full tables (including weekday/weekend splits): [`reports/results.md`](reports/results.md).

| Forecasts on the test period | Trips per hour on one line |
|---|---|
| ![](reports/figures/forecast_examples.png) | ![](reports/figures/schedule_example.png) |

## 3. How it works

### 3.1 City and data (`src/twin/city.py`, `src/twin/data.py`)

* **Network**: 3 radial bus lines (13 stops each, 800 m spacing) crossing at a central hub:
  37 stops, including a university and a stadium.
* **Demand**: a synthetic but realistic generator, so the project runs offline and the simulation
  knows the true passenger behaviour. 140 days (Jan to May 2025) at 15-minute resolution, with:
  * stop-type daily profiles (residential morning peak, business evening peak, lecture peaks),
  * weekends and **Tunisian 2025 public holidays**, **Ramadan** (earlier evening peak plus
    late-night demand after iftar), school vacations,
  * rain, heat, a persistent city-wide daily factor,
  * stadium events with surges spilling over to neighbouring stops,
  * spatially correlated, over-dispersed (negative-binomial) noise.
* **Split**: 98 days for training, 14 for validation, 28 for testing.
* **Real data**: `load_csv_demand()` turns a `timestamp, stop_id, boardings` CSV into the same
  tensor. You can use it with open data such as GTFS plus ridership from Chicago CTA, Madrid EMT,
  Toronto TTC or Île-de-France, or with **Tunisian/regional data if you can get it** (local data
  would make the project stand out).

### 3.2 Forecasting (`src/twin/models/`, `src/twin/train.py`)

Day-ahead setting: at midnight, forecast all 96 slots of the day for all stops, using only
information available then (history, calendar, weather forecast, scheduled events).

| Model | Description |
|---|---|
| Seasonal naive | Same slot one week earlier; quantiles from in-sample relative residuals. |
| LightGBM | One quantile model per level; features: stop, slot, weekday, holiday, Ramadan, school vacation, rain, temperature, event flag, lag-1-day, lag-1-week, daily means. Runs in a separate process (see Notes). |
| **STGCN** (`STQuantileNet`) | **Encoder**: 3 STGCN "sandwich" blocks (gated dilated causal temporal conv, then Chebyshev graph conv (K=3), then gated temporal conv) over the previous day; the dilations 1-32 cover the full 96-slot history. **Decoder**: for each future slot, combines the encoded stop state with a learnable stop embedding (Graph WaveNet style) and known-future covariates, mixes spatially with another graph conv and outputs **monotone (non-crossing) quantiles**. Trained with pinball loss, AdamW, cosine LR and early stopping. 125k parameters. |

The graph adjacency uses a Gaussian kernel of distance between consecutive stops on a line and
between stops within 1.2 km of each other (walking transfers).

### 3.3 Simulation (`src/twin/sim/`)

* **SimPy discrete-event model**: buses run round trips (outbound, layover, inbound, layover)
  from a limited fleet (`simpy.Store`, 12 buses per line). If no bus is at the terminal, the
  departure leaves late.
* Capacity 70, speed 18 km/h, dwell time = 20 s + max(2.5 s × boarding, 1.5 s × alighting).
* Passengers arrive uniformly inside each slot with a destination drawn from a time-dependent
  origin-destination model (to the centre in the morning, home in the evening). They queue
  first-in-first-out and are **left behind** when the bus is full.
* All policies see **exactly the same passengers** (same random seed).

**Timetable policies** (`schedulers.py`), all with **95 trips per line per day**:

* *Uniform*: one bus every 12 minutes.
* *Static peak*: twice the frequency in 7-9h and 16-19h on weekdays.
* *Forecast-driven*: from the forecast (90% quantile by default) and the OD model, compute the
  expected passenger load on every link of the line per hour. The inbound leg is shifted by half
  a cycle, because a bus reaches it later. Turn the busiest-link load into the trips needed at an
  85% target load factor, then share out the trip budget with the D'Hondt rule, with a minimum
  of 3 trips/hour and a cap set by the fleet.
* *Oracle*: the same procedure fed with the true demand, as an upper reference.

## 4. Run it

```bash
git clone https://github.com/jawherkhalifa-drugit/transit-demand-twin.git && cd transit-demand-twin
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # on macOS also: brew install libomp  (needed by LightGBM)

python -m twin.run_all --quick --no-animation   # ~2 min smoke test
python -m twin.run_all                          # full run, ~18 min on a laptop CPU
pytest -q                                       # unit tests
```

Options: `--epochs N`, `--sim-days N`, `--plan-quantile {0.1,0.5,0.9}`, `--seed N`,
`--report-dir DIR`, `--no-animation`. All parameters live in `src/twin/config.py`.

Outputs: figures and `results.md` / `results.json` go to `reports/`. The trained model and raw
forecasts go to `outputs/` (git-ignored).

## 5. Project structure

```
src/twin/
  config.py          all hyper-parameters
  city.py            stops, lines, graph adjacency
  data.py            synthetic demand generator + real CSV loader
  features.py        encoder / decoder feature tensors, splits
  models/stgcn.py    STGCN quantile network, Chebyshev graph conv, pinball loss
  models/baselines.py seasonal naive, LightGBM quantile regression
  train.py           training loop with early stopping
  metrics.py         MAE, RMSE, WAPE, pinball, coverage
  sim/od.py          origin-destination model, expected link loads
  sim/schedulers.py  timetable policies
  sim/engine.py      SimPy bus simulation + KPIs
  viz.py             figures and animated map
  run_all.py         end-to-end pipeline
tests/               unit tests (data, model, scheduler, simulation conservation)
reports/             generated results and figures
```

## 6. Limitations and next steps

* **Synthetic data.** The demand generator is realistic but hand-made, and the simulation uses the
  same OD model that generated the data. Next step: plug in real GTFS plus ridership data.
* Weather "forecasts" are the actual weather (perfect weather forecast assumption).
* Plans are made day-ahead. A rolling, intra-day re-planning step (e.g. every hour with a short
  horizon) could react to surprises such as stadium events.
* Possible extra models: Graph WaveNet, DCRNN, or a Temporal Fusion Transformer.
* Optimisation-based scheduling (e.g. an integer program for headways plus vehicle blocks)
  instead of the proportional heuristic.

## Notes

* On macOS, PyTorch and LightGBM ship different OpenMP runtimes, which crash or deadlock when
  loaded into one process. The pipeline therefore trains LightGBM in a separately spawned process
  (`run_lightgbm_isolated`).
* Results are deterministic for a given `--seed` up to small floating-point differences between
  machines.

## References

* Yu, Yin, Zhu (2018). *Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting.* IJCAI.
* Wu et al. (2019). *Graph WaveNet for Deep Spatial-Temporal Graph Modeling.* IJCAI.
* Li et al. (2018). *Diffusion Convolutional Recurrent Neural Network (DCRNN).* ICLR.
* Defferrard, Bresson, Vandergheynst (2016). *Convolutional Neural Networks on Graphs with Fast Localized Spectral Filtering.* NeurIPS.
* Ke et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
* SimPy: https://simpy.readthedocs.io

## License

MIT
