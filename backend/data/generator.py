"""
Synthetic DER Data Generator & Real-Dataset Loader for GridOptima.

Generates realistic 24-hour (or multi-day) profiles for:
1. Solar PV generation (bell curve + stochastic cloud attenuation)
2. Base & flexible electricity demand (residential + EV dual-peak profiles)
3. Time-of-Use (ToU) electricity pricing (Off-Peak, Shoulder, Peak)
4. Agent hardware specifications (battery capacity, max charge rate, efficiency)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional
import numpy as np
import pandas as pd


SeasonType = Literal["summer", "winter", "monsoon"]
PriceProfileType = Literal["tou_standard", "tou_critical_peak", "flat"]


@dataclass(frozen=True)
class AgentHardwareSpec:
    """Physical parameters for an individual DER agent."""
    agent_id: str
    der_type: Literal["solar_battery_home", "ev_charger_home", "flexible_commercial"]
    battery_capacity_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    charge_efficiency: float
    discharge_efficiency: float
    max_solar_kw: float
    max_base_load_kw: float
    flexible_load_ratio: float
    initial_soc: float = 0.5


def get_default_agent_specs(num_agents: int = 4, seed: int = 42) -> List[AgentHardwareSpec]:
    """
    Create heterogeneous DER agent specifications.
    Starts small (3-5 agents) and scales arbitrarily to N agents.
    """
    if num_agents < 1:
        raise ValueError(f"num_agents must be >= 1, got {num_agents}")

    rng = np.random.default_rng(seed)
    templates = [
        {
            "der_type": "solar_battery_home",
            "battery_capacity_kwh": 13.5,
            "max_charge_kw": 5.0,
            "max_discharge_kw": 5.0,
            "charge_efficiency": 0.95,
            "discharge_efficiency": 0.95,
            "max_solar_kw": 6.0,
            "max_base_load_kw": 3.5,
            "flexible_load_ratio": 0.25,
        },
        {
            "der_type": "ev_charger_home",
            "battery_capacity_kwh": 24.0,
            "max_charge_kw": 7.2,
            "max_discharge_kw": 6.0,
            "charge_efficiency": 0.92,
            "discharge_efficiency": 0.92,
            "max_solar_kw": 4.0,
            "max_base_load_kw": 5.0,
            "flexible_load_ratio": 0.40,
        },
        {
            "der_type": "flexible_commercial",
            "battery_capacity_kwh": 20.0,
            "max_charge_kw": 6.0,
            "max_discharge_kw": 6.0,
            "charge_efficiency": 0.94,
            "discharge_efficiency": 0.94,
            "max_solar_kw": 8.0,
            "max_base_load_kw": 6.5,
            "flexible_load_ratio": 0.45,
        },
    ]

    specs: List[AgentHardwareSpec] = []
    for i in range(num_agents):
        tpl = templates[i % len(templates)]
        scale = float(rng.uniform(0.9, 1.1)) if i >= len(templates) else 1.0
        init_soc = float(np.clip(rng.uniform(0.35, 0.65), 0.2, 0.8))
        specs.append(
            AgentHardwareSpec(
                agent_id=f"der_{i}",
                der_type=tpl["der_type"],
                battery_capacity_kwh=round(tpl["battery_capacity_kwh"] * scale, 2),
                max_charge_kw=round(tpl["max_charge_kw"] * scale, 2),
                max_discharge_kw=round(tpl["max_discharge_kw"] * scale, 2),
                charge_efficiency=tpl["charge_efficiency"],
                discharge_efficiency=tpl["discharge_efficiency"],
                max_solar_kw=round(tpl["max_solar_kw"] * scale, 2),
                max_base_load_kw=round(tpl["max_base_load_kw"] * scale, 2),
                flexible_load_ratio=tpl["flexible_load_ratio"],
                initial_soc=round(init_soc, 3),
            )
        )
    return specs


class DERDataGenerator:
    """
    Generates synthetic time-series profiles for solar generation, agent demand,
    and electricity tariffs, or loads external CSV datasets.
    """

    SEASON_SOLAR_MULTIPLIER: Dict[str, float] = {
        "summer": 1.0,
        "winter": 0.68,
        "monsoon": 0.48,
    }

    SEASON_LOAD_MULTIPLIER: Dict[str, float] = {
        "summer": 1.15,
        "winter": 0.95,
        "monsoon": 0.90,
    }

    def __init__(
        self,
        num_agents: int = 4,
        horizon_hours: int = 24,
        season: SeasonType = "summer",
        price_profile: PriceProfileType = "tou_standard",
        noise_std: float = 0.06,
        seed: int = 42,
    ) -> None:
        if season not in self.SEASON_SOLAR_MULTIPLIER:
            raise ValueError(f"Unsupported season '{season}'. Choose from {list(self.SEASON_SOLAR_MULTIPLIER)}")
        if horizon_hours < 1:
            raise ValueError(f"horizon_hours must be >= 1, got {horizon_hours}")

        self.num_agents = num_agents
        self.horizon_hours = horizon_hours
        self.season: SeasonType = season
        self.price_profile: PriceProfileType = price_profile
        self.noise_std = noise_std
        self.seed = seed
        self.agent_specs = get_default_agent_specs(num_agents=num_agents, seed=seed)

    def _generate_price_curve(self, hours: np.ndarray) -> np.ndarray:
        hour_of_day = hours % 24
        if self.price_profile == "flat":
            return np.full_like(hours, 0.16, dtype=np.float32)

        prices = np.full_like(hours, 0.14, dtype=np.float32)
        off_peak_mask = (hour_of_day < 7) | (hour_of_day >= 23)
        peak_mask = (hour_of_day >= 17) & (hour_of_day <= 22)

        prices[off_peak_mask] = 0.08
        prices[peak_mask] = 0.48 if self.price_profile == "tou_critical_peak" else 0.32
        return prices

    def _generate_solar_curve(
        self, hours: np.ndarray, spec: AgentHardwareSpec, rng: np.random.Generator
    ) -> np.ndarray:
        hour_of_day = hours % 24
        daylight = (hour_of_day >= 6) & (hour_of_day <= 18)
        solar = np.zeros_like(hours, dtype=np.float32)

        phase = np.pi * (hour_of_day[daylight] - 6.0) / 12.0
        base_curve = np.clip(np.sin(phase), 0.0, None) ** 1.4

        cloud_noise = rng.normal(loc=1.0, scale=self.noise_std, size=base_curve.shape)
        cloud_noise = np.clip(cloud_noise, 0.25, 1.10)

        season_mult = self.SEASON_SOLAR_MULTIPLIER[self.season]
        solar[daylight] = (
            spec.max_solar_kw * season_mult * base_curve * cloud_noise
        ).astype(np.float32)
        return np.clip(solar, 0.0, spec.max_solar_kw)

    def _generate_demand_curve(
        self, hours: np.ndarray, spec: AgentHardwareSpec, rng: np.random.Generator
    ) -> np.ndarray:
        hour_of_day = hours % 24
        base_fraction = 0.35

        morning_peak = 0.35 * np.exp(-0.5 * ((hour_of_day - 8.0) / 1.8) ** 2)
        if spec.der_type == "ev_charger_home":
            evening_peak = 0.72 * np.exp(-0.5 * ((hour_of_day - 19.5) / 2.0) ** 2)
        elif spec.der_type == "flexible_commercial":
            evening_peak = 0.55 * np.exp(-0.5 * ((hour_of_day - 16.5) / 3.0) ** 2)
        else:
            evening_peak = 0.60 * np.exp(-0.5 * ((hour_of_day - 19.5) / 2.2) ** 2)

        shape = base_fraction + morning_peak + evening_peak
        noise = rng.normal(loc=1.0, scale=self.noise_std, size=hours.shape)
        noise = np.clip(noise, 0.80, 1.25)

        season_mult = self.SEASON_LOAD_MULTIPLIER[self.season]
        demand = spec.max_base_load_kw * season_mult * shape * noise
        return np.clip(demand, 0.1, spec.max_base_load_kw * 1.35).astype(np.float32)

    def generate_episode_data(
        self, episode_seed: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        seed_to_use = self.seed if episode_seed is None else episode_seed
        rng = np.random.default_rng(seed_to_use)

        hours = np.arange(self.horizon_hours, dtype=np.float32)
        prices = self._generate_price_curve(hours)

        solar_matrix = np.zeros((self.num_agents, self.horizon_hours), dtype=np.float32)
        demand_matrix = np.zeros((self.num_agents, self.horizon_hours), dtype=np.float32)

        for idx, spec in enumerate(self.agent_specs):
            solar_matrix[idx] = self._generate_solar_curve(hours, spec, rng)
            demand_matrix[idx] = self._generate_demand_curve(hours, spec, rng)

        return {
            "hours": hours,
            "prices": prices,
            "solar": solar_matrix,
            "demand": demand_matrix,
        }

    def export_to_csv(self, file_path: str | Path, episode_seed: Optional[int] = None) -> Path:
        data = self.generate_episode_data(episode_seed=episode_seed)
        records = []
        for t in range(self.horizon_hours):
            for idx, spec in enumerate(self.agent_specs):
                records.append(
                    {
                        "step": t,
                        "hour": float(data["hours"][t]),
                        "agent_id": spec.agent_id,
                        "solar_kw": float(data["solar"][idx, t]),
                        "demand_kw": float(data["demand"][idx, t]),
                        "price_per_kwh": float(data["prices"][t]),
                    }
                )
        df = pd.DataFrame(records)
        out_path = Path(file_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        return out_path

    @staticmethod
    def load_from_csv(file_path: str | Path, num_agents: int) -> Dict[str, np.ndarray]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        df = pd.read_csv(path)
        required_cols = {"step", "hour", "agent_id", "solar_kw", "demand_kw", "price_per_kwh"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        steps = sorted(df["step"].unique())
        horizon = len(steps)
        solar_matrix = np.zeros((num_agents, horizon), dtype=np.float32)
        demand_matrix = np.zeros((num_agents, horizon), dtype=np.float32)
        hours = np.zeros(horizon, dtype=np.float32)
        prices = np.zeros(horizon, dtype=np.float32)

        for i in range(num_agents):
            agent_name = f"der_{i}"
            sub = df[df["agent_id"] == agent_name].sort_values("step")
            if len(sub) != horizon:
                raise ValueError(
                    f"Agent '{agent_name}' has {len(sub)} rows, expected {horizon}"
                )
            solar_matrix[i] = sub["solar_kw"].to_numpy(dtype=np.float32)
            demand_matrix[i] = sub["demand_kw"].to_numpy(dtype=np.float32)
            if i == 0:
                hours = sub["hour"].to_numpy(dtype=np.float32)
                prices = sub["price_per_kwh"].to_numpy(dtype=np.float32)

        return {
            "hours": hours,
            "prices": prices,
            "solar": solar_matrix,
            "demand": demand_matrix,
        }