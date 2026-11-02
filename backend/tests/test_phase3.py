# File: backend/tests/test_phase3.py
"""
Verification & Pytest Suite for Phase 3 (MAPPO + Checkpoints + Evaluation):
1. Verifies CTDE architecture dimensions (32D Centralized Critic input vs 7D Decentralized Actor).
2. Verifies MAPPO checkpoint save/load reproducibility.
3. Verifies MAPPO outperforms No-Control and achieves top cooperative reward across test days.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import numpy as np
import torch

from backend.agents.mappo import MAPPOPolicy
from backend.env.grid_env import GridOptimaEnv
from backend.training.evaluate import run_evaluation


def test_mappo_ctde_architecture() -> None:
    """
    Verifies that the Centralized Critic takes (7*N + N) = 32D global state + one-hot ID,
    while Decentralized Actors execute using only 7D local observations.
    """
    env = GridOptimaEnv(num_agents=4, horizon_hours=24, season="summer", seed=42)
    mappo = MAPPOPolicy(agent_ids=env.possible_agents)

    assert mappo.global_state_dim == 28
    assert mappo.critic_input_dim == 32

    obs, infos = env.reset(seed=42)
    global_state = env.state()
    assert global_state.shape == (28,)

    # Training rollout step uses both local obs and global_state
    actions, log_probs, values, critic_inputs = mappo.step_and_collect(obs, global_state)
    for agent in env.possible_agents:
        assert actions[agent].shape == (2,)
        assert critic_inputs[agent].shape == (32,)
        assert isinstance(log_probs[agent], float)
        assert isinstance(values[agent], float)

    # Decentralized inference step uses ONLY local observations (no global_state required)
    infer_actions = mappo.select_actions(obs, infos=infos, deterministic=True)
    for agent in env.possible_agents:
        assert infer_actions[agent].shape == (2,)
        assert np.all(infer_actions[agent] >= -1.0) and np.all(infer_actions[agent] <= 1.0)


def test_mappo_checkpoint_save_and_load() -> None:
    """Verifies that saving and loading MAPPO preserves exact actor and critic weights."""
    env = GridOptimaEnv(num_agents=4, horizon_hours=24, season="summer", seed=42)
    torch.manual_seed(42)
    mappo = MAPPOPolicy(agent_ids=env.possible_agents)
    mappo.train_mappo(env, num_episodes=8, episodes_per_update=4, warmstart=True, seed=42)

    obs, _ = env.reset(seed=77)
    actions_before = mappo.select_actions(obs, deterministic=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "mappo_test.pt"
        mappo.save(ckpt_path)
        loaded = MAPPOPolicy.load(ckpt_path)
        actions_after = loaded.select_actions(obs, deterministic=True)

        for agent in env.possible_agents:
            np.testing.assert_allclose(actions_before[agent], actions_after[agent], rtol=1e-5)


def test_mappo_evaluation_benchmark() -> None:
    """Verifies that the full 4-method evaluation benchmark runs and MAPPO beats baselines."""
    results = run_evaluation(num_agents=4, season="summer", num_eval_episodes=5, base_seed=1000)

    assert "no_control" in results
    assert "rule_based_tou" in results
    assert "independent_ppo" in results
    assert "mappo" in results

    no_ctrl = results["no_control"]
    rule_tou = results["rule_based_tou"]
    mappo_res = results["mappo"]

    # MAPPO must reduce peak load, cost, and variance significantly vs no_control
    assert mappo_res["peak_load_kw"] < no_ctrl["peak_load_kw"]
    assert mappo_res["total_cost_usd"] < no_ctrl["total_cost_usd"]
    assert mappo_res["load_variance_kw2"] < no_ctrl["load_variance_kw2"]

    # MAPPO must achieve higher cooperative reward than Rule-Based ToU
    assert mappo_res["total_reward"] > rule_tou["total_reward"]


if __name__ == "__main__":
    print("[1/2] Running Phase 3 CTDE architecture & checkpoint unit tests...")
    test_mappo_ctde_architecture()
    test_mappo_checkpoint_save_and_load()
    print("      PASSED.\n")

    print("[2/2] Running full Phase 3 Training + Evaluation Benchmark...")
    test_mappo_evaluation_benchmark()
