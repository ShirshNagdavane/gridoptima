
# File: backend/api/main.py
"""
GridOptima FastAPI Backend Server (Phase 4).

Features:
1. Startup model loader (`lifespan`): Loads trained MAPPO and IPPO checkpoints in
   inference-only mode (`.eval()`). Never trains inside the API.
2. Scenario CRUD: Create and list custom grid scenarios (num_agents, season, price_profile).
3. Asynchronous Simulation Engine: Runs PettingZoo `GridOptimaEnv` in a background task,
   logging every step to InfluxDB and broadcasting live frames via WebSockets.
4. Evaluation & Training Curves API: Serves head-to-head RL vs Baseline metrics and
   training convergence curves for the Next.js + D3.js frontend.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import torch

from backend.agents.baselines import BasePolicy, NoControlPolicy, RuleBasedToUPolicy
from backend.agents.ippo import IPPOPolicy
from backend.agents.mappo import MAPPOPolicy
from backend.api.schemas import (
    PolicyLiteral,
    RunMetricsResponse,
    RunMetricsSummary,
    ScenarioCreate,
    ScenarioResponse,
    SimulationStartRequest,
    SimulationStatusResponse,
)
from backend.data.generator import get_default_agent_specs
from backend.db.influx_client import InfluxLogger
from backend.env.grid_env import GridOptimaEnv
from backend.training.metrics import compare_policies, compute_episode_metrics

logger = logging.getLogger("gridoptima.api")


class ScalablePolicyAdapter(BasePolicy):
    """
    Wraps a trained 4-agent MAPPOPolicy or IPPOPolicy so it can execute zero-shot
    decentralized inference on scenarios with any number of agents N (e.g., 3 to 20).
    """

    def __init__(self, base_policy: BasePolicy) -> None:
        self.base_policy = base_policy
        self.name = base_policy.name

    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Dict[str, Any]]] = None,
        deterministic: bool = True,
    ) -> Dict[str, np.ndarray]:
        if isinstance(self.base_policy, (NoControlPolicy, RuleBasedToUPolicy)):
            return self.base_policy.select_actions(observations, infos, deterministic)

        actions: Dict[str, np.ndarray] = {}
        trained_ids = getattr(self.base_policy, "agent_ids", ["der_0"])
        num_trained = len(trained_ids)

        with torch.no_grad():
            for idx, (agent_id, obs) in enumerate(observations.items()):
                mapped_id = agent_id if agent_id in trained_ids else trained_ids[idx % num_trained]
                if isinstance(self.base_policy, MAPPOPolicy):
                    actor = self.base_policy.actors[mapped_id]
                    obs_t = torch.as_tensor(
                        obs, dtype=torch.float32, device=self.base_policy.device
                    ).unsqueeze(0)
                    act_t, _, _ = actor.get_action_and_logprob(obs_t, deterministic=deterministic)
                    actions[agent_id] = act_t.squeeze(0).cpu().numpy().astype(np.float32)
                elif isinstance(self.base_policy, IPPOPolicy):
                    model = self.base_policy.models[mapped_id]
                    obs_t = torch.as_tensor(
                        obs, dtype=torch.float32, device=self.base_policy.device
                    ).unsqueeze(0)
                    act_t, _, _, _ = model.get_action_and_value(obs_t, deterministic=deterministic)
                    actions[agent_id] = act_t.squeeze(0).cpu().numpy().astype(np.float32)
                else:
                    actions[agent_id] = np.zeros(2, dtype=np.float32)
        return actions


class AppState:
    """Holds loaded inference models, scenarios, active simulations, and InfluxDB logger."""

    def __init__(self) -> None:
        self.influx = InfluxLogger()
        self.policies: Dict[str, BasePolicy] = {
            "no_control": NoControlPolicy(),
            "rule_based_tou": RuleBasedToUPolicy(),
        }
        self.scenarios: Dict[str, ScenarioResponse] = {}
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.run_tasks: Dict[str, asyncio.Task[None]] = {}
        self.ws_subscribers: Dict[str, List[ asyncio.Queue[Dict[str, Any]] ]] = {}

    def load_models(self) -> None:
        mappo_ckpt = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "checkpoints"
            / "mappo_best.pt"
        )
        ippo_ckpt = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "checkpoints"
            / "ippo_baseline.pt"
        )

        if mappo_ckpt.exists():
            mappo = MAPPOPolicy.load(mappo_ckpt, device="cpu")
            self.policies["mappo"] = ScalablePolicyAdapter(mappo)
            logger.info("Loaded trained MAPPO checkpoint from %s", mappo_ckpt)
        else:
            logger.warning(
                "MAPPO checkpoint not found at %s; initializing default weights",
                mappo_ckpt,
            )
            default_mappo = MAPPOPolicy(
                agent_ids=["der_0", "der_1", "der_2", "der_3"]
            )
            self.policies["mappo"] = ScalablePolicyAdapter(default_mappo)

        if ippo_ckpt.exists():
            ippo = IPPOPolicy.load(ippo_ckpt, device="cpu")
            self.policies["independent_ppo"] = ScalablePolicyAdapter(ippo)
            logger.info("Loaded trained IPPO checkpoint from %s", ippo_ckpt)
        else:
            default_ippo = IPPOPolicy(
                agent_ids=["der_0", "der_1", "der_2", "der_3"]
            )
            self.policies["independent_ppo"] = ScalablePolicyAdapter(default_ippo)

    def seed_default_scenarios(self) -> None:
        presets = [
            ScenarioCreate(
                name="Summer Standard ToU (4 DERs)",
                num_agents=4,
                horizon_hours=24,
                season="summer",
                price_profile="tou_standard",
                noise_std=0.06,
                seed=42,
            ),
            ScenarioCreate(
                name="Critical Peak Stress Test (6 DERs)",
                num_agents=6,
                horizon_hours=24,
                season="summer",
                price_profile="tou_critical_peak",
                noise_std=0.08,
                seed=108,
            ),
            ScenarioCreate(
                name="Monsoon Low-Solar Grid (4 DERs)",
                num_agents=4,
                horizon_hours=24,
                season="monsoon",
                price_profile="tou_standard",
                noise_std=0.07,
                seed=77,
            ),
        ]
        for idx, preset in enumerate(presets):
            scen_id = f"scen_default_{idx + 1}"
            specs = [vars(s) for s in get_default_agent_specs(preset.num_agents, preset.seed)]
            self.scenarios[scen_id] = ScenarioResponse(
                scenario_id=scen_id,
                created_at=datetime.now(timezone.utc).isoformat(),
                agent_specs=specs,
                **preset.model_dump(),
            )


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads RL checkpoints at startup and cleans up background tasks/DB on shutdown."""
    state.load_models()
    state.seed_default_scenarios()
    yield
    for task in state.run_tasks.values():
        if not task.done():
            task.cancel()
    state.influx.close()


app = FastAPI(
    title="GridOptima MARL API",
    description="Cooperative Multi-Agent RL for Distributed Energy Resource Scheduling & Grid Load Balancing",
    version="1.0.0",
    lifespan=lifespan,
)
@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok"}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _compute_run_summary(
    env: GridOptimaEnv, baseline_env: GridOptimaEnv, policy_name: str
) -> RunMetricsSummary:
    """Computes final metrics and relative percentage reductions vs No-Control baseline."""
    rl_m = compute_episode_metrics(env, policy_name=policy_name)
    base_m = compute_episode_metrics(baseline_env, policy_name="no_control")

    peak_red = 100.0 * (base_m.peak_load_kw - rl_m.peak_load_kw) / max(base_m.peak_load_kw, 1e-6)
    cost_red = 100.0 * (base_m.total_cost_usd - rl_m.total_cost_usd) / max(base_m.total_cost_usd, 1e-6)
    var_red = 100.0 * (base_m.load_variance_kw2 - rl_m.load_variance_kw2) / max(base_m.load_variance_kw2, 1e-6)

    return RunMetricsSummary(
        policy_name=policy_name,
        peak_load_kw=rl_m.peak_load_kw,
        baseline_peak_load_kw=base_m.peak_load_kw,
        peak_reduction_pct=round(peak_red, 2),
        total_cost_usd=rl_m.total_cost_usd,
        baseline_total_cost_usd=base_m.total_cost_usd,
        cost_reduction_pct=round(cost_red, 2),
        load_variance_kw2=rl_m.load_variance_kw2,
        baseline_load_variance_kw2=base_m.load_variance_kw2,
        variance_reduction_pct=round(var_red, 2),
        mean_battery_cycles=rl_m.mean_battery_cycles,
        peak_to_avg_ratio=rl_m.peak_to_avg_ratio,
        total_reward=rl_m.total_reward,
    )


async def _broadcast_to_subscribers(run_id: str, message: Dict[str, Any]) -> None:
    queues = state.ws_subscribers.get(run_id, [])
    for q in list(queues):
        await q.put(message)


async def _execute_simulation_run(
    run_id: str,
    scenario: ScenarioResponse,
    policy_name: PolicyLiteral,
    step_delay_ms: int,
    episode_seed: int,
) -> None:
    """
    Background coroutine that steps the PettingZoo ParallelEnv alongside a synchronized
    No-Control reference environment, logs each step to InfluxDB, and streams to WebSockets.
    """
    run_info = state.runs[run_id]
    policy = state.policies[policy_name]
    no_ctrl = state.policies["no_control"]

    env = GridOptimaEnv(
        num_agents=scenario.num_agents,
        horizon_hours=scenario.horizon_hours,
        season=scenario.season,
        price_profile=scenario.price_profile,
        noise_std=scenario.noise_std,
        seed=scenario.seed,
    )
    baseline_env = GridOptimaEnv(
        num_agents=scenario.num_agents,
        horizon_hours=scenario.horizon_hours,
        season=scenario.season,
        price_profile=scenario.price_profile,
        noise_std=scenario.noise_std,
        seed=scenario.seed,
    )

    try:
        obs, infos = env.reset(seed=episode_seed)
        b_obs, b_infos = baseline_env.reset(seed=episode_seed)

        while env.agents and run_info["status"] == "running":
            step_idx = env.current_step
            actions = policy.select_actions(obs, infos=infos, deterministic=True)
            b_actions = no_ctrl.select_actions(b_obs, infos=b_infos, deterministic=True)

            obs, rewards, _, _, infos = env.step(actions)
            b_obs, _, _, _, b_infos = baseline_env.step(b_actions)

            step_record = env.history[-1]
            base_step_record = baseline_env.history[-1]
            step_record["baseline_cost_usd"] = base_step_record["total_cost_usd"]

            # Add serialized action vector to each agent's step payload for frontend charts
            for agent_id, act_arr in actions.items():
                step_record["agents"][agent_id]["action"] = [
                    round(float(act_arr[0]), 4),
                    round(float(act_arr[1]), 4),
                ]

            # Write step points to InfluxDB (and in-memory mirror)
            state.influx.write_simulation_step(
                run_id=run_id,
                policy_name=policy_name,
                step_index=step_idx,
                agents_info=step_record["agents"],
                actions=actions,
            )

            run_info["current_step"] = step_idx + 1
            run_info["history"].append(step_record)

            await _broadcast_to_subscribers(
                run_id,
                {
                    "type": "step",
                    "run_id": run_id,
                    "policy": policy_name,
                    "current_step": step_idx + 1,
                    "total_steps": scenario.horizon_hours,
                    "data": step_record,
                },
            )

            if step_delay_ms > 0:
                await asyncio.sleep(step_delay_ms / 1000.0)
            else:
                await asyncio.sleep(0)

        if run_info["status"] == "running":
            summary = _compute_run_summary(env, baseline_env, policy_name=policy_name)
            run_info["metrics"] = summary.model_dump()
            run_info["status"] = "completed"
            await _broadcast_to_subscribers(
                run_id,
                {
                    "type": "completed",
                    "run_id": run_id,
                    "policy": policy_name,
                    "metrics": run_info["metrics"],
                },
            )
    except asyncio.CancelledError:
        run_info["status"] = "stopped"
        await _broadcast_to_subscribers(
            run_id, {"type": "stopped", "run_id": run_id, "current_step": run_info["current_step"]}
        )
    except Exception as exc:
        logger.exception("Simulation run %s failed: %s", run_id, exc)
        run_info["status"] = "failed"
        await _broadcast_to_subscribers(
            run_id, {"type": "error", "run_id": run_id, "detail": str(exc)}
        )


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "loaded_policies": list(state.policies.keys()),
        "influxdb_connected": state.influx.is_connected,
        "influxdb_url": state.influx.url,
        "scenarios_count": len(state.scenarios),
        "active_runs": sum(1 for r in state.runs.values() if r["status"] == "running"),
    }


@app.post("/api/scenarios", response_model=ScenarioResponse, status_code=201)
async def create_scenario(payload: ScenarioCreate) -> ScenarioResponse:
    scenario_id = f"scen_{uuid.uuid4().hex[:8]}"
    specs = [vars(s) for s in get_default_agent_specs(payload.num_agents, payload.seed)]
    scenario = ScenarioResponse(
        scenario_id=scenario_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        agent_specs=specs,
        **payload.model_dump(),
    )
    state.scenarios[scenario_id] = scenario
    return scenario


@app.get("/api/scenarios", response_model=List[ScenarioResponse])
async def list_scenarios() -> List[ScenarioResponse]:
    return list(state.scenarios.values())


@app.post("/api/simulations/start", response_model=SimulationStatusResponse, status_code=202)
async def start_simulation(req: SimulationStartRequest) -> SimulationStatusResponse:
    scenario = state.scenarios.get(req.scenario_id)
    if scenario is None:
        raise HTTPException(status_code=404, detail=f"Scenario '{req.scenario_id}' not found")

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    started_at = datetime.now(timezone.utc).isoformat()

    state.runs[run_id] = {
        "run_id": run_id,
        "scenario_id": req.scenario_id,
        "policy": req.policy,
        "status": "running",
        "current_step": 0,
        "total_steps": scenario.horizon_hours,
        "started_at": started_at,
        "metrics": None,
        "history": [],
    }
    state.ws_subscribers[run_id] = []

    task = asyncio.create_task(
        _execute_simulation_run(
            run_id=run_id,
            scenario=scenario,
            policy_name=req.policy,
            step_delay_ms=req.step_delay_ms,
            episode_seed=req.episode_seed or scenario.seed,
        )
    )
    state.run_tasks[run_id] = task

    return SimulationStatusResponse(
        run_id=run_id,
        scenario_id=req.scenario_id,
        policy=req.policy,
        status="running",
        current_step=0,
        total_steps=scenario.horizon_hours,
        started_at=started_at,
    )


@app.post("/api/simulations/{run_id}/stop", response_model=SimulationStatusResponse)
async def stop_simulation(run_id: str) -> SimulationStatusResponse:
    run_info = state.runs.get(run_id)
    if run_info is None:
        raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found")

    task = state.run_tasks.get(run_id)
    if task is not None and not task.done():
        run_info["status"] = "stopped"
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    return SimulationStatusResponse(
        run_id=run_info["run_id"],
        scenario_id=run_info["scenario_id"],
        policy=run_info["policy"],
        status=run_info["status"],
        current_step=run_info["current_step"],
        total_steps=run_info["total_steps"],
        started_at=run_info["started_at"],
    )


@app.get("/api/simulations", response_model=List[SimulationStatusResponse])
async def list_simulations() -> List[SimulationStatusResponse]:
    return [
        SimulationStatusResponse(
            run_id=r["run_id"],
            scenario_id=r["scenario_id"],
            policy=r["policy"],
            status=r["status"],
            current_step=r["current_step"],
            total_steps=r["total_steps"],
            started_at=r["started_at"],
        )
        for r in state.runs.values()
    ]


@app.get("/api/simulations/{run_id}/metrics", response_model=RunMetricsResponse)
async def get_simulation_metrics(run_id: str) -> RunMetricsResponse:
    run_info = state.runs.get(run_id)
    if run_info is None:
        raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found")

    points = state.influx.query_run_points(run_id)
    return RunMetricsResponse(
        run_id=run_info["run_id"],
        scenario_id=run_info["scenario_id"],
        policy=run_info["policy"],
        status=run_info["status"],
        current_step=run_info["current_step"],
        total_steps=run_info["total_steps"],
        metrics=RunMetricsSummary(**run_info["metrics"]) if run_info["metrics"] else None,
        history=run_info["history"],
        influx_points_count=len(points),
    )


@app.get("/api/simulations/{run_id}/timeseries")
async def get_simulation_timeseries(
    run_id: str, agent_id: Optional[str] = Query(default=None)
) -> Dict[str, Any]:
    if run_id not in state.runs:
        raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found")
    points = state.influx.query_run_points(run_id=run_id, agent_id=agent_id)
    return {"run_id": run_id, "agent_id": agent_id, "count": len(points), "points": points}


@app.get("/api/comparison")
async def compare_rl_vs_baselines(
    scenario_id: Optional[str] = Query(default=None),
    num_eval_episodes: int = Query(default=3, ge=1, le=10),
) -> Dict[str, Any]:
    """
    Compares all 4 policies (no_control, rule_based_tou, independent_ppo, mappo).
    If scenario_id is omitted and precomputed `evaluation_comparison.json` exists,
    serves the cached benchmark immediately; otherwise runs live evaluation on the scenario.
    """
    eval_file = Path(__file__).resolve().parents[1] / "data" / "results" / "evaluation_comparison.json"
    if scenario_id is None and eval_file.exists():
        with eval_file.open("r", encoding="utf-8") as f:
            return {"source": "cached_benchmark", "results": json.load(f)}

    scen = state.scenarios.get(scenario_id or "scen_default_1")
    if scen is None:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found")

    env = GridOptimaEnv(
        num_agents=scen.num_agents,
        horizon_hours=scen.horizon_hours,
        season=scen.season,
        price_profile=scen.price_profile,
        noise_std=scen.noise_std,
        seed=scen.seed,
    )
    policies_list = [
        state.policies["no_control"],
        state.policies["rule_based_tou"],
        state.policies["independent_ppo"],
        state.policies["mappo"],
    ]
    results = compare_policies(
        env=env,
        policies=policies_list,
        num_eval_episodes=num_eval_episodes,
        base_seed=1000,
    )
    return {"source": "live_scenario_evaluation", "scenario": scen.model_dump(), "results": results}


@app.get("/api/training-curves")
async def get_training_curves() -> Dict[str, Any]:
    curves_file = Path(__file__).resolve().parents[1] / "data" / "results" / "training_curves.json"
    if not curves_file.exists():
        raise HTTPException(
            status_code=404,
            detail="Training curves file not found. Run `python -m backend.training.train` first.",
        )
    with curves_file.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.websocket("/ws/simulation/{run_id}")
async def simulation_websocket(websocket: WebSocket, run_id: str) -> None:
    """
    Streams each simulation step live to the connected client.
    Also replays any steps that already occurred before the client connected.
    """
    await websocket.accept()
    run_info = state.runs.get(run_id)
    if run_info is None:
        await websocket.send_json({"type": "error", "detail": f"Run '{run_id}' not found"})
        await websocket.close(code=1008)
        return

    queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
    state.ws_subscribers.setdefault(run_id, []).append(queue)

    try:
        # Replay already-executed steps so client state is immediately synchronized
        for past_step in list(run_info["history"]):
            await websocket.send_json(
                {
                    "type": "step",
                    "run_id": run_id,
                    "policy": run_info["policy"],
                    "current_step": past_step["step"] + 1,
                    "total_steps": run_info["total_steps"],
                    "data": past_step,
                }
            )

        if run_info["status"] == "completed":
            await websocket.send_json(
                {
                    "type": "completed",
                    "run_id": run_id,
                    "policy": run_info["policy"],
                    "metrics": run_info["metrics"],
                }
            )
            return

        if run_info["status"] in ("stopped", "failed"):
            await websocket.send_json(
                {"type": run_info["status"], "run_id": run_id, "current_step": run_info["current_step"]}
            )
            return

        # Stream live steps as they arrive from the background task
        while True:
            msg = await queue.get()
            await websocket.send_json(msg)
            if msg.get("type") in ("completed", "stopped", "error"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        if run_id in state.ws_subscribers and queue in state.ws_subscribers[run_id]:
            state.ws_subscribers[run_id].remove(queue)
