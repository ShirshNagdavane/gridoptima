# File: backend/env/grid_env.py
"""
GridOptima PettingZoo ParallelEnv for Cooperative Multi-Agent DER Scheduling.

VIVA NOTES ON RL FORMULATION:
1. Observation Space (7D continuous Box per agent, normalized to [-1, 1]):
   [soc, solar_norm, demand_norm, price_norm, sin_hour, cos_hour, prev_grid_load_norm]
   - Local observables allow decentralized execution (actors only need local smart-meter
     readings + a broadcast grid load signal).
2. Action Space (2D continuous Box[-1.0, 1.0] per agent):
   - action[0] (a_batt): Battery charge/discharge command in [-1, 1].
     Positive = charge battery; Negative = discharge battery.
   - action[1] (a_flex): Flexible demand modulation in [-1, 1].
     Negative = curtail/defer flexible load; Positive = shift/increase flexible load.
3. Reward Function (Cooperative):
   r_i = - (w_cost * cost_i + w_deg * degradation_i + w_curtail * discomfort_i)
         - w_peak * max(0, L_grid - L_target)^2
         - w_var * (L_grid - L_target)^2
   - Combines individual economic rationality with a shared quadratic penalty on grid peak
     and deviation from target load so agents learn to flatten the aggregate load curve.
"""

from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pettingzoo import ParallelEnv

from backend.data.generator import (
    AgentHardwareSpec,
    DERDataGenerator,
    PriceProfileType,
    SeasonType,
)


class GridOptimaEnv(ParallelEnv):
    """
    Multi-Agent Reinforcement Learning environment for Distributed Energy Resource
    scheduling and grid load balancing.
    """

    metadata = {"render_modes": ["human"], "name": "gridoptima_v1"}

    def __init__(
        self,
        num_agents: int = 4,
        horizon_hours: int = 24,
        season: SeasonType = "summer",
        price_profile: PriceProfileType = "tou_standard",
        noise_std: float = 0.06,
        dataset_csv_path: Optional[str] = None,
        seed: int = 42,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.num_agents_cfg = num_agents
        self.horizon_hours = horizon_hours
        self.season: SeasonType = season
        self.price_profile: PriceProfileType = price_profile
        self.noise_std = noise_std
        self.dataset_csv_path = dataset_csv_path
        self.base_seed = seed
        self.render_mode = render_mode
        self.dt_hours = 1.0  # 1-hour simulation intervals

        # Data generator & physical agent specifications
        self.data_gen = DERDataGenerator(
            num_agents=num_agents,
            horizon_hours=horizon_hours,
            season=season,
            price_profile=price_profile,
            noise_std=noise_std,
            seed=seed,
        )
        self.agent_specs: List[AgentHardwareSpec] = self.data_gen.agent_specs
        self.spec_map: Dict[str, AgentHardwareSpec] = {
            spec.agent_id: spec for spec in self.agent_specs
        }

        # PettingZoo required attributes
        self.possible_agents: List[str] = [spec.agent_id for spec in self.agent_specs]
        self.agents: List[str] = []

        # Normalization constants for stable neural network inputs
        self.max_power_norm = 10.0  # kW per agent reference
        self.max_price_norm = 0.50  # $/kWh reference
        self.max_grid_load_norm = float(num_agents * 8.0)

        # Reward weighting hyperparameters (tuned so terms have balanced magnitudes)
        self.w_cost = 1.5       # Weight on individual electricity cost ($)
        self.w_deg = 0.02       # Battery cycle degradation penalty ($/kWh cycled)
        self.w_curtail = 0.15   # Comfort/deferral penalty for shifting load
        self.w_peak = 0.08      # Shared quadratic penalty for exceeding target peak load
        self.w_var = 0.03       # Shared quadratic penalty for deviating from flat target load
        self.feed_in_tariff_ratio = 0.50  # Exported power earns 50% of current retail ToU price

        # Pre-populate spaces dictionaries for compatibility
        self._observation_spaces = {
            agent: spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
            for agent in self.possible_agents
        }
        self._action_spaces = {
            agent: spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
            for agent in self.possible_agents
        }

        # Internal episode state variables
        self.current_step: int = 0
        self.episode_data: Dict[str, np.ndarray] = {}
        self.soc: Dict[str, float] = {}
        self.prev_grid_load_kw: float = 0.0
        self.target_grid_load_kw: float = 0.0
        self.history: List[Dict[str, Any]] = []

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> gym.spaces.Space:
        return self._observation_spaces[agent]

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> gym.spaces.Space:
        return self._action_spaces[agent]

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
        """Resets the environment to t=0 and returns initial observations and infos."""
        self.agents = self.possible_agents[:]
        self.current_step = 0
        self.history = []

        ep_seed = self.base_seed if seed is None else seed
        if self.dataset_csv_path is not None:
            self.episode_data = DERDataGenerator.load_from_csv(
                self.dataset_csv_path, num_agents=self.num_agents_cfg
            )
        else:
            self.episode_data = self.data_gen.generate_episode_data(episode_seed=ep_seed)

        # Initialize battery State of Charge (SoC) per agent
        self.soc = {
            spec.agent_id: float(spec.initial_soc) for spec in self.agent_specs
        }

        # Target grid load is the mean net baseline demand (demand - solar) across the day
        net_baseline = np.sum(
            self.episode_data["demand"] - self.episode_data["solar"], axis=0
        )
        self.target_grid_load_kw = float(np.maximum(np.mean(net_baseline), 1.0))
        self.prev_grid_load_kw = float(net_baseline[0])

        observations = {agent: self._get_obs(agent) for agent in self.agents}
        infos = {
            agent: {
                "step": self.current_step,
                "soc": self.soc[agent],
                "target_grid_load_kw": self.target_grid_load_kw,
            }
            for agent in self.agents
        }
        return observations, infos

    def _get_obs(self, agent: str) -> np.ndarray:
        """Constructs the 7-dimensional normalized observation vector for a single agent."""
        idx = self.possible_agents.index(agent)
        t = min(self.current_step, self.horizon_hours - 1)

        soc_val = float(self.soc[agent])  # in [0, 1]
        solar_kw = float(self.episode_data["solar"][idx, t])
        demand_kw = float(self.episode_data["demand"][idx, t])
        price = float(self.episode_data["prices"][t])
        hour = float(self.episode_data["hours"][t] % 24.0)

        # Cyclical time encoding so hour 23 and hour 0 are adjacent
        angle = 2.0 * np.pi * (hour / 24.0)
        sin_time = float(np.sin(angle))
        cos_time = float(np.cos(angle))

        obs = np.array(
            [
                np.clip(soc_val, 0.0, 1.0),
                np.clip(solar_kw / self.max_power_norm, 0.0, 1.0),
                np.clip(demand_kw / self.max_power_norm, 0.0, 1.0),
                np.clip(price / self.max_price_norm, 0.0, 1.0),
                sin_time,
                cos_time,
                np.clip(self.prev_grid_load_kw / self.max_grid_load_norm, -1.0, 1.0),
            ],
            dtype=np.float32,
        )
        return obs

    def state(self) -> np.ndarray:
        """
        Returns the global state vector for Centralized Training (MAPPO Critic).
        Concatenates all agents' local observations into a flat float32 array.
        """
        states = [self._get_obs(agent) for agent in self.possible_agents]
        return np.concatenate(states, axis=0).astype(np.float32)

    def step(
        self, actions: Dict[str, np.ndarray]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]],
    ]:
        """
        Executes simultaneous actions for all DER agents at the current hour:
        1. Enforces physical battery SoC constraints (10% min reserve, 95% max charge ceiling).
        2. Computes actual battery power, shifted demand, and individual net load.
        3. Aggregates total grid load and computes cooperative rewards.
        """
        if not self.agents:
            return {}, {}, {}, {}, {}

        t = self.current_step
        price = float(self.episode_data["prices"][t])
        hour = float(self.episode_data["hours"][t])

        agent_net_loads: Dict[str, float] = {}
        agent_batt_kw: Dict[str, float] = {}
        agent_flex_kw: Dict[str, float] = {}
        agent_local_costs: Dict[str, float] = {}
        agent_local_penalties: Dict[str, float] = {}
        baseline_net_loads: Dict[str, float] = {}

        soc_min, soc_max = 0.10, 0.95

        for idx, agent in enumerate(self.agents):
            spec = self.spec_map[agent]
            raw_act = np.asarray(actions.get(agent, np.zeros(2)), dtype=np.float32)
            raw_act = np.clip(raw_act, -1.0, 1.0)
            a_batt = float(raw_act[0])
            a_flex = float(raw_act[1])

            solar_kw = float(self.episode_data["solar"][idx, t])
            base_demand_kw = float(self.episode_data["demand"][idx, t])
            baseline_net_loads[agent] = base_demand_kw - solar_kw

            current_soc = self.soc[agent]

            # 1. Physical Battery Power & SoC Update
            if a_batt >= 0.0:
                desired_charge_kw = a_batt * spec.max_charge_kw
                max_possible_charge_kw = (
                    (soc_max - current_soc) * spec.battery_capacity_kwh
                ) / (spec.charge_efficiency * self.dt_hours)
                actual_batt_kw = float(np.clip(desired_charge_kw, 0.0, max_possible_charge_kw))
                delta_soc = (
                    actual_batt_kw * spec.charge_efficiency * self.dt_hours
                ) / spec.battery_capacity_kwh
            else:
                desired_discharge_kw = (-a_batt) * spec.max_discharge_kw
                max_possible_discharge_kw = (
                    (current_soc - soc_min)
                    * spec.battery_capacity_kwh
                    * spec.discharge_efficiency
                ) / self.dt_hours
                actual_discharge_kw = float(
                    np.clip(desired_discharge_kw, 0.0, max_possible_discharge_kw)
                )
                actual_batt_kw = -actual_discharge_kw
                delta_soc = -(
                    actual_discharge_kw / spec.discharge_efficiency * self.dt_hours
                ) / spec.battery_capacity_kwh

            self.soc[agent] = float(np.clip(current_soc + delta_soc, soc_min, soc_max))

            # 2. Flexible Load Shifting / Curtailment
            max_shift_kw = base_demand_kw * spec.flexible_load_ratio
            flex_delta_kw = a_flex * max_shift_kw
            effective_demand_kw = max(0.0, base_demand_kw + flex_delta_kw)

            # 3. Net Power Drawn from Grid by Agent i (kW)
            # Net load = effective demand + battery charging - solar generation
            net_load_kw = effective_demand_kw + actual_batt_kw - solar_kw

            # 4. Individual Electricity Cost ($)
            if net_load_kw >= 0.0:
                energy_cost = net_load_kw * price * self.dt_hours
            else:
                # Exporting surplus power to grid at feed-in tariff
                energy_cost = net_load_kw * (price * self.feed_in_tariff_ratio) * self.dt_hours

            degradation_cost = self.w_deg * abs(actual_batt_kw) * self.dt_hours
            curtail_discomfort = self.w_curtail * (a_flex ** 2) * max_shift_kw

            agent_net_loads[agent] = float(net_load_kw)
            agent_batt_kw[agent] = float(actual_batt_kw)
            agent_flex_kw[agent] = float(flex_delta_kw)
            agent_local_costs[agent] = float(energy_cost)
            agent_local_penalties[agent] = float(
                self.w_cost * energy_cost + degradation_cost + curtail_discomfort
            )

        # 5. Aggregate Grid Load & Shared Cooperative Penalty
        total_grid_load_kw = float(sum(agent_net_loads.values()))
        baseline_grid_load_kw = float(sum(baseline_net_loads.values()))

        # Penalize peak load above 1.25x target average load + variance around target load
        peak_threshold_kw = 1.25 * self.target_grid_load_kw
        peak_excess_kw = max(0.0, total_grid_load_kw - peak_threshold_kw)
        load_deviation_kw = total_grid_load_kw - self.target_grid_load_kw

        shared_grid_penalty = (
            self.w_peak * (peak_excess_kw ** 2)
            + self.w_var * (load_deviation_kw ** 2)
        ) / float(len(self.agents))

        # 6. Compute Final Cooperative Reward per Agent
        rewards: Dict[str, float] = {}
        infos: Dict[str, Dict[str, Any]] = {}

        for idx, agent in enumerate(self.agents):
            reward_val = -(agent_local_penalties[agent] + shared_grid_penalty)
            rewards[agent] = float(reward_val)

            infos[agent] = {
                "step": t,
                "hour": hour,
                "price": price,
                "solar_kw": float(self.episode_data["solar"][idx, t]),
                "base_demand_kw": float(self.episode_data["demand"][idx, t]),
                "battery_kw": agent_batt_kw[agent],
                "flex_delta_kw": agent_flex_kw[agent],
                "net_load_kw": agent_net_loads[agent],
                "baseline_net_load_kw": baseline_net_loads[agent],
                "soc": self.soc[agent],
                "cost_usd": agent_local_costs[agent],
                "grid_load_kw": total_grid_load_kw,
                "baseline_grid_load_kw": baseline_grid_load_kw,
                "target_grid_load_kw": self.target_grid_load_kw,
                "shared_grid_penalty": float(shared_grid_penalty),
                "reward": float(reward_val),
            }

        # Record step summary for evaluation and API/InfluxDB streaming
        self.history.append(
            {
                "step": t,
                "hour": hour,
                "price": price,
                "grid_load_kw": total_grid_load_kw,
                "baseline_grid_load_kw": baseline_grid_load_kw,
                "target_grid_load_kw": self.target_grid_load_kw,
                "total_cost_usd": float(sum(agent_local_costs.values())),
                "mean_reward": float(np.mean(list(rewards.values()))),
                "agents": {agent: infos[agent] for agent in self.agents},
            }
        )

        self.prev_grid_load_kw = total_grid_load_kw
        self.current_step += 1

        is_done = self.current_step >= self.horizon_hours
        terminations = {agent: is_done for agent in self.agents}
        truncations = {agent: False for agent in self.agents}

        observations = {agent: self._get_obs(agent) for agent in self.agents}

        if is_done:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def render(self) -> None:
        if not self.history:
            return
        last = self.history[-1]
        print(
            f"[Step {last['step']:02d} | Hour {last['hour']:02.0f}:00] "
            f"Price: ${last['price']:.2f}/kWh | "
            f"Grid Load: {last['grid_load_kw']:6.2f} kW "
            f"(Baseline: {last['baseline_grid_load_kw']:6.2f} kW) | "
            f"Step Cost: ${last['total_cost_usd']:5.2f} | "
            f"Mean Reward: {last['mean_reward']:6.3f}"
        )

    def close(self) -> None:
        pass