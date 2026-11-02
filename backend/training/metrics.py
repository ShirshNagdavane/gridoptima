# File: backend/training/metrics.py
"""
GridOptima Evaluation Metrics & Multi-Method Benchmarking Engine.

Computes the 4 required evaluation metrics across any policy:
1. Peak Load (kW): Maximum aggregate grid demand over the 24-hour horizon.
2. Total Cost ($): Total net electricity bill across all DER agents.
3. Load Variance (kW^2): Variance of aggregate grid load over time (measures load flattening).
4. Battery Cycles (EFC): Mean Equivalent Full Cycles per agent:
      EFC_i = sum_t(|P_batt,i(t)| * dt) / (2 * Capacity_i)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from backend.agents.baselines import BasePolicy
from backend.env.grid_env import GridOptimaEnv


@dataclass
class EpisodeMetrics:
    """Quantitative metrics for a single evaluated episode."""
    policy_name: str
    peak_load_kw: float
    total_cost_usd: float
    load_variance_kw2: float
    mean_battery_cycles: float
    peak_to_avg_ratio: float
    total_reward: float


def compute_episode_metrics(env: GridOptimaEnv, policy_name: str) -> EpisodeMetrics:
    """
    Computes the 4 core grid & DER metrics from a completed GridOptimaEnv.history trace.
    """
    if not env.history:
        raise RuntimeError("Cannot compute metrics on an empty environment history.")

    grid_loads = np.array([step["grid_load_kw"] for step in env.history], dtype=np.float64)
    total_cost = float(sum(step["total_cost_usd"] for step in env.history))
    total_reward = float(sum(step["mean_reward"] for step in env.history))

    peak_load_kw = float(np.max(grid_loads))
    load_variance_kw2 = float(np.var(grid_loads))

    mean_positive_load = float(np.maximum(np.mean(np.maximum(grid_loads, 0.0)), 1e-3))
    peak_to_avg_ratio = float(peak_load_kw / mean_positive_load)

    # Calculate Equivalent Full Cycles (EFC) per battery
    cycles_per_agent: List[float] = []
    for spec in env.agent_specs:
        agent_id = spec.agent_id
        total_energy_throughput_kwh = sum(
            abs(step["agents"][agent_id]["battery_kw"]) * env.dt_hours
            for step in env.history
        )
        efc = total_energy_throughput_kwh / (2.0 * spec.battery_capacity_kwh)
        cycles_per_agent.append(float(efc))

    mean_battery_cycles = float(np.mean(cycles_per_agent))

    return EpisodeMetrics(
        policy_name=policy_name,
        peak_load_kw=round(peak_load_kw, 3),
        total_cost_usd=round(total_cost, 3),
        load_variance_kw2=round(load_variance_kw2, 3),
        mean_battery_cycles=round(mean_battery_cycles, 4),
        peak_to_avg_ratio=round(peak_to_avg_ratio, 3),
        total_reward=round(total_reward, 3),
    )


def evaluate_policy(
    env: GridOptimaEnv,
    policy: BasePolicy,
    num_eval_episodes: int = 5,
    base_seed: int = 1000,
) -> Dict[str, Any]:
    """
    Evaluates a policy deterministically across `num_eval_episodes` fixed seeds
    so all baselines and RL methods are tested on identical weather/load realizations.
    """
    episodes: List[EpisodeMetrics] = []
    last_trajectory: List[Dict[str, Any]] = []

    for i in range(num_eval_episodes):
        obs, infos = env.reset(seed=base_seed + i)
        while env.agents:
            actions = policy.select_actions(obs, infos=infos, deterministic=True)
            obs, _, _, _, infos = env.step(actions)

        metrics = compute_episode_metrics(env, policy_name=policy.name)
        episodes.append(metrics)
        if i == 0:
            last_trajectory = list(env.history)

    summary = {
        "policy_name": policy.name,
        "num_eval_episodes": num_eval_episodes,
        "peak_load_kw": round(float(np.mean([m.peak_load_kw for m in episodes])), 2),
        "total_cost_usd": round(float(np.mean([m.total_cost_usd for m in episodes])), 2),
        "load_variance_kw2": round(float(np.mean([m.load_variance_kw2 for m in episodes])), 2),
        "mean_battery_cycles": round(float(np.mean([m.mean_battery_cycles for m in episodes])), 3),
        "peak_to_avg_ratio": round(float(np.mean([m.peak_to_avg_ratio for m in episodes])), 2),
        "total_reward": round(float(np.mean([m.total_reward for m in episodes])), 2),
        "sample_trajectory": last_trajectory,
    }
    return summary


def compare_policies(
    env: GridOptimaEnv,
    policies: List[BasePolicy],
    num_eval_episodes: int = 5,
    base_seed: int = 1000,
    save_json_path: Optional[str | Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluates multiple policies on the exact same scenarios and computes relative
    improvements against the No-Control baseline.
    """
    results: Dict[str, Dict[str, Any]] = {}
    for policy in policies:
        summary = evaluate_policy(
            env=env,
            policy=policy,
            num_eval_episodes=num_eval_episodes,
            base_seed=base_seed,
        )
        results[policy.name] = summary

    # Compute percentage reductions relative to 'no_control' if present
    ref = results.get("no_control")
    if ref is not None:
        for name, res in results.items():
            peak_red = 100.0 * (ref["peak_load_kw"] - res["peak_load_kw"]) / max(ref["peak_load_kw"], 1e-6)
            cost_red = 100.0 * (ref["total_cost_usd"] - res["total_cost_usd"]) / max(ref["total_cost_usd"], 1e-6)
            var_red = 100.0 * (ref["load_variance_kw2"] - res["load_variance_kw2"]) / max(ref["load_variance_kw2"], 1e-6)
            res["peak_reduction_pct"] = round(peak_red, 2)
            res["cost_reduction_pct"] = round(cost_red, 2)
            res["variance_reduction_pct"] = round(var_red, 2)

    if save_json_path is not None:
        out_path = Path(save_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Save compact metrics + first episode trajectory for frontend plotting
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    return results


def format_comparison_table(results: Dict[str, Dict[str, Any]]) -> str:
    """Formats evaluation results into a clean ASCII table for CLI & viva logs."""
    lines = [
        "=" * 102,
        f"{'Method':<18} | {'Peak Load (kW)':<16} | {'Total Cost ($)':<16} | "
        f"{'Load Var (kW^2)':<17} | {'Batt Cycles':<12} | {'Episode Reward':<14}",
        "-" * 102,
    ]
    for name, m in results.items():
        peak_str = f"{m['peak_load_kw']:6.2f}"
        cost_str = f"${m['total_cost_usd']:5.2f}"
        var_str = f"{m['load_variance_kw2']:7.2f}"
        if "peak_reduction_pct" in m and name != "no_control":
            peak_str += f" ({m['peak_reduction_pct']:+5.1f}%)"
            cost_str += f" ({m['cost_reduction_pct']:+5.1f}%)"
            var_str += f" ({m['variance_reduction_pct']:+5.1f}%)"

        lines.append(
            f"{name:<18} | {peak_str:<16} | {cost_str:<16} | "
            f"{var_str:<17} | {m['mean_battery_cycles']:<12.3f} | {m['total_reward']:<14.2f}"
        )
    lines.append("=" * 102)
    return "\n".join(lines)
