from dataclasses import dataclass, field


@dataclass
class BatteryConfig:
    capacity_mwh: float = 10.0
    power_mw: float = 2.0
    fcas_power_mw: float = 1.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min: float = 0.05
    soc_max: float = 0.95
    dt_hours: float = 5.0 / 60.0
    episode_steps: int = 288
    window_size: int = 32
    market_features: int = 7
    degradation_cost: float = 1.0
    gamma: float = 0.999
    potential_ema_tau: float = 0.9
    seed: int = 42
    n_step: int = 5
    shaping_beta: float = 0.0
    terminal_soc_weight: float = 0.0
    dropout: float = 0.1
    # Market logits are multiplied by this factor before the softmax so that the
    # allocation can reach the corners of the simplex (tanh outputs lie in [-1, 1]).
    allocation_logit_scale: float = 5.0
    region_names: tuple[str, ...] = field(
        default_factory=lambda: ("VIC", "NSW", "QLD", "SA", "TAS")
    )

