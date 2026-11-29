"""Central configuration for the whole pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    seed: int = 7

    # ---------------- data ----------------
    start_date: str = "2025-01-06"  # a Monday
    n_days: int = 140
    slots_per_day: int = 96  # 15-minute slots
    train_days: int = 98
    val_days: int = 14  # the rest is test
    service_start_slot: int = 20  # 05:00
    quantiles: tuple = (0.1, 0.5, 0.9)
    demand_scale: float = 4.0  # overall ridership level

    # ---------------- deep model ----------------
    hidden: int = 48
    node_emb: int = 8
    cheb_k: int = 3
    dropout: float = 0.1
    epochs: int = 40
    batch_size: int = 32
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 7
    train_stride: int = 4  # forecast origins every hour during training

    # ---------------- LightGBM ----------------
    lgbm_rounds: int = 400
    lgbm_lr: float = 0.05
    lgbm_leaves: int = 63

    # ---------------- simulation ----------------
    capacity: int = 70
    fleet_per_line: int = 12
    speed_kmh: float = 18.0
    layover_min: float = 5.0
    base_headway_min: float = 12.0  # defines the daily trip budget for every policy
    min_trips_per_hour: int = 3  # max headway 20 min
    plan_quantile: float = 0.9  # plan for peaks, not averages
    target_load_factor: float = 0.85
    sim_days: int = 28  # number of test days simulated (the whole test period)

    out_dir: str = "outputs"
    report_dir: str = "reports"
    device: str = "cpu"
    extra: dict = field(default_factory=dict)

    @property
    def test_days(self) -> int:
        return self.n_days - self.train_days - self.val_days

    @property
    def horizon(self) -> int:
        return self.slots_per_day

    def quick(self) -> "Config":
        """Smaller settings for a fast smoke run."""
        self.epochs = 4
        self.lgbm_rounds = 60
        self.sim_days = 2
        return self
