# File: backend/training/train.py
"""
Standalone CLI Training Script for GridOptima (Phase 3).

Trains:
1. Independent PPO (IPPO) baseline -> saves `backend/data/checkpoints/ippo_baseline.pt`
2. MAPPO (Centralized Critic, Decentralized Actors) -> saves `backend/data/checkpoints/mappo_best.pt`
   and `backend/data/checkpoints/mappo_latest.pt`
3. Exports full training reward & metric curves to `backend/data/results/training_curves.json`
   for the FastAPI backend and Next.js + D3.js frontend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List
import numpy as np
import torch

from backend.agents.ippo import IPPOPolicy
from backend.agents.mappo import MAPPOPolicy
from backend.env.grid_env import GridOptimaEnv


def run_training_pipeline(
    num_agents: int = 4,
    horizon_hours: int = 24,
    season: str = "summer",
    price_profile: str = "tou_standard",
    mappo_episodes: int = 200,
    ippo_episodes: int = 140,
    seed: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    ckpt_dir = Path("backend/data/checkpoints")
    results_dir = Path("backend/data/results")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    env = GridOptimaEnv(
        num_agents=num_agents,
        horizon_hours=horizon_hours,
        season=season,  # type: ignore[arg-type]
        price_profile=price_profile,  # type: ignore[arg-type]
        seed=seed,
    )

    print("=" * 96)
    print(
        f"GRIDOPTIMA STANDALONE TRAINING PIPELINE | Agents: {num_agents} | "
        f"Season: {season} | Tariff: {price_profile}"
    )
    print("=" * 96)

    # 1. Train Independent PPO (IPPO) Baseline
    t0 = time.time()
    print(f"[1/2] Training Independent PPO (IPPO) for {ippo_episodes} episodes...")
    ippo = IPPOPolicy(
        agent_ids=env.possible_agents,
        hidden_dim=64,
        lr=1.5e-3,
        ent_coef=0.005,
    )
    ippo_rewards = ippo.train_ippo(
        env=env, num_episodes=ippo_episodes, episodes_per_update=4, seed=seed
    )
    ippo_ckpt = ckpt_dir / "ippo_baseline.pt"
    ippo.save(ippo_ckpt)
    print(
        f"      IPPO Finished in {time.time() - t0:.1f}s | "
        f"Start 10-Ep Avg: {np.mean(ippo_rewards[:10]):.2f} -> "
        f"Final 10-Ep Avg: {np.mean(ippo_rewards[-10:]):.2f}"
    )
    print(f"      Saved IPPO checkpoint -> {ippo_ckpt}")

    # 2. Train MAPPO (Centralized Critic + Decentralized Actors)
    t1 = time.time()
    print(f"\n[2/2] Training MAPPO (CTDE) for {mappo_episodes} episodes...")
    mappo = MAPPOPolicy(
        agent_ids=env.possible_agents,
        actor_hidden_dim=64,
        critic_hidden_dim=128,
        actor_lr=4e-4,
        critic_lr=1e-3,
        ent_coef=0.002,
    )
    mappo_best_ckpt = ckpt_dir / "mappo_best.pt"
    mappo_latest_ckpt = ckpt_dir / "mappo_latest.pt"

    mappo_logs: List[Dict[str, float]] = mappo.train_mappo(
        env=env,
        num_episodes=mappo_episodes,
        episodes_per_update=4,
        warmstart=True,
        seed=seed,
        best_checkpoint_path=mappo_best_ckpt,
    )
    mappo.save(mappo_latest_ckpt)

    mappo_rewards = [entry["reward"] for entry in mappo_logs]
    print(
        f"      MAPPO Finished in {time.time() - t1:.1f}s | "
        f"Start 10-Ep Avg: {np.mean(mappo_rewards[:10]):.2f} -> "
        f"Final 10-Ep Avg: {np.mean(mappo_rewards[-10:]):.2f}"
    )
    print(f"      Saved Best MAPPO checkpoint   -> {mappo_best_ckpt}")
    print(f"      Saved Latest MAPPO checkpoint -> {mappo_latest_ckpt}")

    # 3. Save Training Curves JSON for API & D3.js Frontend
    curves_payload = {
        "metadata": {
            "num_agents": num_agents,
            "horizon_hours": horizon_hours,
            "season": season,
            "price_profile": price_profile,
            "mappo_episodes": mappo_episodes,
            "ippo_episodes": ippo_episodes,
        },
        "ippo_reward_curve": [round(float(r), 3) for r in ippo_rewards],
        "mappo_reward_curve": [round(float(r), 3) for r in mappo_rewards],
        "mappo_training_history": mappo_logs,
    }
    curves_path = results_dir / "training_curves.json"
    with curves_path.open("w", encoding="utf-8") as f:
        json.dump(curves_payload, f, indent=2)

    print(f"\nSaved training curves log -> {curves_path}")
    print("=" * 96)
    return curves_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GridOptima MARL Policies (MAPPO & IPPO)")
    parser.add_argument("--num-agents", type=int, default=4, help="Number of DER agents")
    parser.add_argument("--episodes", type=int, default=200, help="Number of MAPPO training episodes")
    parser.add_argument("--ippo-episodes", type=int, default=140, help="Number of IPPO episodes")
    parser.add_argument("--season", type=str, default="summer", choices=["summer", "winter", "monsoon"])
    parser.add_argument(
        "--price-profile",
        type=str,
        default="tou_standard",
        choices=["tou_standard", "tou_critical_peak", "flat"],
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_training_pipeline(
        num_agents=args.num_agents,
        season=args.season,
        price_profile=args.price_profile,
        mappo_episodes=args.episodes,
        ippo_episodes=args.ippo_episodes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()