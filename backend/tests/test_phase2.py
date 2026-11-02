# File: backend/tests/test_phase2.py
"""
Verification & Pytest Suite for Phase 2:
1. No-Control and Rule-Based ToU baseline validation
2. Independent PPO (IPPO) training, convergence, and checkpoint save/load test
3. Multi-episode evaluation comparing all 3 baselines on Peak Load, Cost, Variance, and Cycles
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import numpy as np

from backend.agents.baselines import NoControlPolicy, RuleBasedToUPolicy
from backend.agents.ippo import IPPOPolicy
from backend.env.grid_env import GridOptimaEnv
from backend.training.metrics import (
    compare_policies,
    evaluate_policy,
    format_comparison_table,
)


def test_rule_based_improves_over_no_control() -> None:
    """Verifies that Rule-Based ToU reduces both Peak Load and Total Cost vs No-Control."""
    env = GridOptimaEnv(num_agents=4, horizon_hours=24, season="summer", seed=42)
    no_ctrl = NoControlPolicy()
    rule_tou = RuleBasedToUPolicy()

    res_no = evaluate_policy(env, no_ctrl, num_eval_episodes=3, base_seed=500)
    res_rule = evaluate_policy(env, rule_tou, num_eval_episodes=3, base_seed=500)

    assert res_rule["peak_load_kw"] < res_no["peak_load_kw"], "Rule-Based should reduce peak load"
    assert res_rule["total_cost_usd"] < res_no["total_cost_usd"], "Rule-Based should reduce total cost"
    assert res_no["mean_battery_cycles"] == 0.0, "No-Control should have 0 battery cycles"
    assert res_rule["mean_battery_cycles"] > 0.1, "Rule-Based should actively cycle batteries"


def test_ippo_checkpoint_roundtrip() -> None:
    """Verifies IPPO training step and deterministic checkpoint save/load."""
    env = GridOptimaEnv(num_agents=4, horizon_hours=24, season="summer", seed=42)
    ippo = IPPOPolicy(agent_ids=env.possible_agents, hidden_dim=64, lr=1e-3)
    rewards = ippo.train_ippo(env, num_episodes=8, episodes_per_update=4, seed=42)
    assert len(rewards) == 8

    obs, _ = env.reset(seed=99)
    actions_before = ippo.select_actions(obs, deterministic=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "ippo_test.pt"
        ippo.save(ckpt_path)
        loaded_ippo = IPPOPolicy.load(ckpt_path)
        actions_after = loaded_ippo.select_actions(obs, deterministic=True)

        for agent in env.possible_agents:
            np.testing.assert_allclose(actions_before[agent], actions_after[agent], rtol=1e-5)


def run_phase2_benchmark() -> None:
    print("=" * 102)
    print("GRIDOPTIMA PHASE 2 BENCHMARK: Baselines (No-Control vs Rule-Based ToU vs Independent PPO)")
    print("=" * 102)

    env = GridOptimaEnv(num_agents=4, horizon_hours=24, season="summer", seed=42)

    print("[1/3] Initializing NoControlPolicy and RuleBasedToUPolicy...")
    no_ctrl = NoControlPolicy()
    rule_tou = RuleBasedToUPolicy()

    print("[2/3] Training Independent PPO (IPPO) baseline for 120 episodes (~10 seconds)...")
    torch.manual_seed(42)
    np.random.seed(42)
    ippo = IPPOPolicy(
        agent_ids=env.possible_agents,
        hidden_dim=64,
        lr=1.5e-3,
        ent_coef=0.005,
    )
    reward_curve = ippo.train_ippo(env, num_episodes=120, episodes_per_update=4, seed=42)
    print(
        f"      IPPO Training Complete | Initial 10-Ep Avg Reward: {np.mean(reward_curve[:10]):.2f} "
        f"-> Final 10-Ep Avg Reward: {np.mean(reward_curve[-10:]):.2f}"
    )

    ckpt_path = Path("backend/data/checkpoints/ippo_baseline.pt")
    ippo.save(ckpt_path)
    print(f"      Saved IPPO checkpoint to: {ckpt_path}")

    print("\n[3/3] Evaluating all 3 baseline policies across 5 unseen test days...")
    json_out = Path("backend/data/results/phase2_baselines.json")
    results = compare_policies(
        env=env,
        policies=[no_ctrl, rule_tou, ippo],
        num_eval_episodes=5,
        base_seed=1000,
        save_json_path=json_out,
    )

    print(format_comparison_table(results))
    print(f"Saved evaluation report to: {json_out}")


if __name__ == "__main__":
    import torch

    print("Running Phase 2 unit checks...")
    test_rule_based_improves_over_no_control()
    test_ippo_checkpoint_roundtrip()
    print("Unit checks PASSED.\n")

    run_phase2_benchmark()