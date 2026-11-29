import numpy as np
import pytest

from twin.city import build_city
from twin.config import Config
from twin.data import generate_demand
from twin.features import build_tensors, split_origins
from twin.metrics import forecast_metrics
from twin.models.baselines import seasonal_naive
from twin.sim import schedulers as sch
from twin.sim.engine import (cycle_time, generate_passengers, max_trips_per_hour,
                             simulate_line_day, summarise)
from twin.sim.od import destination_probs, expected_link_loads, line_boardings


@pytest.fixture(scope="module")
def setup():
    cfg = Config(n_days=35, train_days=21, val_days=7)
    city = build_city()
    data = generate_demand(city, cfg)
    return cfg, city, data


def test_city_graph(setup):
    _, city, _ = setup
    assert city.n == 37
    w = city.adjacency()
    assert np.allclose(w, w.T) and (np.diag(w) == 0).all()
    assert (w.sum(1) > 0).all()  # no isolated stops


def test_demand_shapes_and_service_hours(setup):
    cfg, city, data = setup
    assert data.y.shape == (cfg.n_days, 96, city.n)
    assert (data.y >= 0).all()
    assert data.y[:, :20].sum() == 0  # no demand before 05:00


def test_tensors_and_origins(setup):
    cfg, _, data = setup
    t = build_tensors(data, cfg)
    o = split_origins(cfg)
    assert t.enc.shape[:2] == t.dec.shape[:2] == t.y.shape
    assert o["train"].min() >= 7 * 96 and o["test"].max() + 96 <= t.T
    assert (o["test"] % 96 == 0).all()


def test_seasonal_naive_quantiles_ordered(setup):
    cfg, _, data = setup
    t = build_tensors(data, cfg)
    o = split_origins(cfg)["test"]
    p = seasonal_naive(t.y, o, cfg)
    assert p.shape == (len(o), 96, t.N, 3)
    assert (np.diff(p, axis=-1) >= -1e-6).all()
    m = forecast_metrics(p, np.stack([t.y[x:x + 96] for x in o]), cfg.quantiles,
                         np.arange(96) >= 20)
    assert m["MAE"] > 0


def test_stgcn_forward_and_monotone():
    torch = pytest.importorskip("torch")
    from twin.models.stgcn import STQuantileNet, cheb_polynomials, pinball_loss

    city = build_city()
    cheb = cheb_polynomials(city.adjacency(), 3)
    net = STQuantileNet(city.n, 4, 17, cheb, hidden=16)
    enc = torch.randn(2, 4, city.n, 96)
    dec = torch.randn(2, city.n, 96, 17)
    out = net(enc, dec)
    assert out.shape == (2, city.n, 96, 3)
    assert (out[..., 1:] >= out[..., :-1]).all()
    loss = pinball_loss(out, torch.rand(2, city.n, 96), (0.1, 0.5, 0.9))
    loss.backward()


def test_allocate_respects_budget_and_bounds():
    w = np.array([0, 1, 10, 30, 5, 0, 2.0])
    c = sch.allocate(w, budget=40, min_per_hour=3, max_per_hour=8)
    assert c.sum() == 40 and c.min() >= 3 and c.max() <= 8
    assert c[3] == 8  # busiest hour gets capped


def test_link_loads_conserve_passengers():
    city = build_city()
    line = city.lines[0]
    P = destination_probs(city, line, offday=False)
    b = np.ones((96, len(line.stops)))
    out, inn = expected_link_loads(b, P)
    # everyone boarding at the first stop travels the first outbound link
    assert np.allclose(out[:, 0], 1.0)
    assert np.allclose(inn[:, -1], 1.0)


def test_simulation_conserves_passengers(setup):
    cfg, city, data = setup
    line = city.lines[1]
    P = destination_probs(city, line, offday=False)
    rng = np.random.default_rng(0)
    b = rng.binomial(data.y[3][:, line.stops].astype(int), 0.5)
    pax = generate_passengers(b, P, rng)
    total = sum(len(a) for a, _ in pax.values())
    assert total == b.sum()
    sched = sch.uniform_schedule(cfg, max_trips_per_hour(city, line, cfg))
    assert len(sched) == sch.daily_budget(cfg)
    r = simulate_line_day(city, line, pax, sched, cfg)
    assert r.n_passengers == total
    assert len(r.waits) + r.n_unserved == total
    assert (r.waits >= 0).all()
    assert r.trip_max_load.max() <= cfg.capacity
    s = summarise([r], cfg)
    assert s["trips"] == len(sched)


def test_forecast_schedule_uses_same_budget(setup):
    cfg, city, data = setup
    line = city.lines[0]
    P = destination_probs(city, line, offday=False)
    b = line_boardings(city, line, data.y[2])
    s = sch.forecast_schedule(b, P, cfg, cycle_time(city, line, cfg) / 2,
                              max_trips_per_hour(city, line, cfg))
    assert len(s) == sch.daily_budget(cfg)


def test_uniform_schedule_is_uniform():
    cfg = Config()
    s = np.array(sch.uniform_schedule(cfg, max_per_hour=8))
    per_hour = np.bincount((s // 60).astype(int), minlength=24)[sch.service_hours(cfg)]
    assert (per_hour == per_hour[0]).all()
