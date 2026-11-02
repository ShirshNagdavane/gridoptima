# File: backend/api/schemas.py
"""
Pydantic v2 Schemas for the GridOptima FastAPI Backend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

SeasonLiteral = Literal["summer", "winter", "monsoon"]
PriceProfileLiteral = Literal["tou_standard", "tou_critical_peak", "flat"]
PolicyLiteral = Literal["mappo", "independent_ppo", "rule_based_tou", "no_control"]
RunStatusLiteral = Literal["running", "completed", "stopped", "failed"]


class ScenarioCreate(BaseModel):
    name: str = Field(
        default="Summer Standard ToU (4 DERs)",
        min_length=2,
        max_length=80,
        description="Human-readable scenario title",
    )
    num_agents: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Number of cooperative DER agents in the microgrid",
    )
    horizon_hours: int = Field(
        default=24,
        ge=6,
        le=168,
        description="Simulation duration in hours",
    )
    season: SeasonLiteral = Field(default="summer")
    price_profile: PriceProfileLiteral = Field(default="tou_standard")
    noise_std: float = Field(default=0.06, ge=0.0, le=0.25)
    seed: int = Field(default=42, ge=0)


class ScenarioResponse(ScenarioCreate):
    scenario_id: str
    created_at: str
    agent_specs: List[Dict[str, Any]]


class SimulationStartRequest(BaseModel):
    scenario_id: str = Field(..., description="ID of the scenario to simulate")
    policy: PolicyLiteral = Field(
        default="mappo",
        description="Control policy to execute ('mappo', 'independent_ppo', 'rule_based_tou', 'no_control')",
    )
    step_delay_ms: int = Field(
        default=120,
        ge=0,
        le=2000,
        description="Delay in milliseconds between steps for live WebSocket visualization",
    )
    episode_seed: Optional[int] = Field(
        default=1000,
        description="Seed for repeatable weather/demand generation",
    )


class SimulationStatusResponse(BaseModel):
    run_id: str
    scenario_id: str
    policy: PolicyLiteral
    status: RunStatusLiteral
    current_step: int
    total_steps: int
    started_at: str


class RunMetricsSummary(BaseModel):
    policy_name: str
    peak_load_kw: float
    baseline_peak_load_kw: float
    peak_reduction_pct: float
    total_cost_usd: float
    baseline_total_cost_usd: float
    cost_reduction_pct: float
    load_variance_kw2: float
    baseline_load_variance_kw2: float
    variance_reduction_pct: float
    mean_battery_cycles: float
    peak_to_avg_ratio: float
    total_reward: float


class RunMetricsResponse(BaseModel):
    run_id: str
    scenario_id: str
    policy: PolicyLiteral
    status: RunStatusLiteral
    current_step: int
    total_steps: int
    metrics: Optional[RunMetricsSummary] = None
    history: List[Dict[str, Any]]
    influx_points_count: int
