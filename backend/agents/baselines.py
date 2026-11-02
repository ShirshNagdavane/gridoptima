
# File: backend/agents/baselines.py
"""
Baseline Controllers for GridOptima:
1. NoControlPolicy: Passive grid baseline (batteries idle, no load shifting).
2. RuleBasedToUPolicy: Heuristic Time-of-Use & Solar Surplus smart-inverter controller.

VIVA NOTE:
Rule-based ToU controllers reduce individual bills but suffer from 'Synchronized Rebound
Peaks' when all homes trigger charging at the exact same off-peak tariff boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class BasePolicy(ABC):
    """Common interface for all baselines and RL policies in GridOptima."""

    name: str = "base_policy"

    @abstractmethod
    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Dict[str, Any]]] = None,
        deterministic: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Returns a dict mapping agent_id -> 2D numpy action in [-1, 1]^2."""
        raise NotImplementedError


class NoControlPolicy(BasePolicy):
    """
    Baseline 1: Uncontrolled DERs.
    - Battery action = 0.0 (no charging or discharging)
    - Flexible load action = 0.0 (no load shifting or curtailment)
    """

    name = "no_control"

    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Dict[str, Any]]] = None,
        deterministic: bool = True,
    ) -> Dict[str, np.ndarray]:
        return {
            agent: np.zeros(2, dtype=np.float32)
            for agent in observations.keys()
        }


class RuleBasedToUPolicy(BasePolicy):
    """
    Baseline 2: Heuristic Time-of-Use (ToU) + Solar Self-Consumption Controller.

    Recall normalized observation vector per agent (7D):
      obs[0]: soc in [0, 1]
      obs[1]: solar_kw / 10.0
      obs[2]: demand_kw / 10.0
      obs[3]: price / 0.50
      obs[4]: sin(2*pi*hour/24)
      obs[5]: cos(2*pi*hour/24)
      obs[6]: prev_grid_load_norm in [-1, 1]
    """

    name = "rule_based_tou"

    def __init__(
        self,
        off_peak_price_threshold: float = 0.10,
        peak_price_threshold: float = 0.25,
    ) -> None:
        self.off_peak_price_threshold = off_peak_price_threshold
        self.peak_price_threshold = peak_price_threshold

    
    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Dict[str, Any]]] = None,
        deterministic: bool = True,
    ) -> Dict[str, np.ndarray]:
        actions: Dict[str, np.ndarray] = {}

        for agent, obs in observations.items():
            soc = float(obs[0])
            solar_kw = float(obs[1] * 10.0)
            demand_kw = float(obs[2] * 10.0)
            price = float(obs[3] * 0.50)

            net_surplus_kw = solar_kw - demand_kw

            # Case 1: Peak tariff - discharge battery and reduce demand
            if price >= self.peak_price_threshold:
                if soc > 0.15:
                    a_batt = -float(
                        np.clip((soc - 0.10) * 1.25, 0.35, 0.85)
                    )
                else:
                    a_batt = 0.0

                a_flex = -0.45

            # Case 2: Genuine solar surplus - charge only from surplus
            elif net_surplus_kw > 0.25:
                if soc < 0.92:
                    # 7.2 kW is the largest battery charging limit
                    # in the default hardware specifications.
                    # This prevents requested charging from exceeding
                    # the available individual solar surplus.
                    a_batt = float(
                        np.clip(net_surplus_kw / 7.2, 0.0, 0.85)
                    )
                else:
                    a_batt = 0.0

                # Do not artificially increase daytime demand.
                a_flex = 0.0

            # Case 3: Off-peak tariff - avoid synchronized grid charging
            elif price <= self.off_peak_price_threshold:
                a_batt = 0.0
                a_flex = 0.0

            # Case 4: Shoulder tariff - preserve battery
            else:
                a_batt = 0.0
                a_flex = 0.0

            actions[agent] = np.array(
                [a_batt, a_flex], dtype=np.float32
            )

        return actions
