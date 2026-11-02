# File: backend/training/evaluate.py
"""
Standalone Evaluation Script for GridOptima (Phase 3).

Compares all 4 methods on unseen test episodes:
1. no_control (Passive baseline)
2. rule_based_tou (Heuristic ToU + Solar self-consumption controller)
3. independent_ppo (Decentralized PPO with local critics)
4. mappo (Centralized Training with Decentralized Execution MARL)

Outputs formatted comparison table and saves `backend/data/results/evaluation_comparison.json`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from backend.agents.baselines import NoControlPolicy, RuleBasedToUPolicy
from backend.agents.ippo import IPPOPolicy
from backend.agents.mappo import MAPPOPolicy
from backend.env.grid_env import GridOptimaEnv
from backend.training.metrics import compare_policies, format_comparison_table
from backend.training.train import run_training_pipeline


def run_evaluation(
    num_agents: int = 4,
    season: str = "summer",
    price_profile: str = "tou_standard",
    num_eval_episodes: int = 5,
    base_seed: int = 1000,
) -> Dict[str, Dict[str, Any]]:
    mappo_ckpt = Path("backend/data/checkpoints/mappo_best.pt")
    ippo_ckpt = Path("backend/data/checkpoints/ippo_baseline.pt")

    # Automatically run training if checkpoints haven't been generated yet
    if not mappo_ckpt.exists() or not ippo_ckpt.exists():
        print("Checkpoints not found on disk. Running training pipeline first...")
        run_training_pipeline(
            num_agents=num_agents,
            season=season,
            price_profile=price_profile,
        )

    env = GridOptimaEnv(
        num_agents=num_agents,
        horizon_hours=24,
        season=season,  # type: ignore[arg-type]
        price_profile=price_profile,  # type: ignore[arg-type]
        seed=base_seed,
    )

    no_ctrl = NoControlPolicy()
    rule_tou = RuleBasedToUPolicy()
    ippo = IPPOPolicy.load(ippo_ckpt)
    mappo = MAPPOPolicy.load(mappo_ckpt)

    out_json = Path("backend/data/results/evaluation_comparison.json")
    results = compare_policies(
        env=env,
        policies=[no_ctrl, rule_tou, ippo, mappo],
        num_eval_episodes=num_eval_episodes,
        base_seed=base_seed,
        save_json_path=out_json,
    )

    print("\n" + "=" * 102)
    print(
        f"GRIDOPTIMA FINAL METHOD COMPARISON ({num_eval_episodes} Unseen Test Days | "
        f"Season: {season} | Tariff: {price_profile})"
    )
    print(format_comparison_table(results))
    print(f"Saved full evaluation report & trajectories -> {out_json}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GridOptima RL & Baseline Methods")
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--season", type=str, default="summer", choices=["summer", "winter", "monsoon"])
    parser.add_argument(
        "--price-profile",
        type=str,
        default="tou_standard",
        choices=["tou_standard", "tou_critical_peak", "flat"],
    )
    args = parser.parse_args()

    run_evaluation(
        num_agents=args.num_agents,
        season=args.season,
        price_profile=args.price_profile,
        num_eval_episodes=args.eval_episodes,
    )


if __name__ == "__main__":
    main()
