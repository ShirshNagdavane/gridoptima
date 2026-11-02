# File: backend/tests/test_phase1.py
"""
Verification & Pytest Suite for Phase 1:
1. Synthetic Data Generator & CSV Loader validation
2. Official PettingZoo `parallel_api_test` compliance check
3. Full 24-hour simulation rollout with diagnostic summary
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import numpy as np
from pettingzoo.test import parallel_api_test

from backend.data.generator import DERDataGenerator
from backend.env.grid_env import GridOptimaEnv


def test_data_generator_and_csv_loader() -> None:
    """Verifies synthetic profiles and CSV export/import round-trip."""
    gen = DERDataGenerator(num_agents=4, horizon_hours=24, season="summer", seed=42)
    data = gen.generate_episode_data()

    assert data["hours"].shape == (24,)
    assert data["prices"].shape == (24,)
    assert data["solar"].shape == (4, 24)
    assert data["demand"].shape == (4, 24)
    assert np.all(data["solar"] >= 0.0)
    assert np.all(data["demand"] > 0.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "sample_scenario.csv"
        gen.export_to_csv(csv_path, episode_seed=42)
        loaded = DERDataGenerator.load_from_csv(csv_path, num_agents=4)
        np.testing.assert_allclose(data["solar"], loaded["solar"], rtol=1e-5)
        np.testing.assert_allclose(data["demand"], loaded["demand"], rtol=1e-5)
        np.testing.assert_allclose(data["prices"], loaded["prices"], rtol=1e-5)


def test_pettingzoo_parallel_api_compliance() -> None:
    """Runs PettingZoo's official parallel_api_test to guarantee strict API compliance."""
    env = GridOptimaEnv(num_agents=4, horizon_hours=24, season="summer", seed=42)
    parallel_api_test(env, num_cycles=50)


def run_24h_diagnostic_rollout() -> None:
    """Runs a full 24-hour episode and prints step-by-step diagnostics."""
    print("=" * 88)
    print("GRIDOPTIMA PHASE 1 DIAGNOSTIC: 4-Agent 24-Hour Simulation Rollout")
    print("=" * 88)

    env = GridOptimaEnv(
        num_agents=4,
        horizon_hours=24,
        season="summer",
        price_profile="tou_standard",
        seed=42,
        render_mode="human",
    )

    obs, infos = env.reset(seed=42)
    print(f"Active DER Agents : {env.possible_agents}")
    for spec in env.agent_specs:
        print(
            f"  - {spec.agent_id} ({spec.der_type}): "
            f"Batt={spec.battery_capacity_kwh} kWh, "
            f"MaxSolar={spec.max_solar_kw} kW, "
            f"MaxLoad={spec.max_base_load_kw} kW, "
            f"InitSoC={spec.initial_soc:.0%}"
        )
    print(f"Global State Shape: {env.state().shape} (7 dims x {len(env.possible_agents)} agents)")
    print("-" * 88)

    rng = np.random.default_rng(123)
    while env.agents:
        actions = {
            agent: rng.uniform(low=-0.5, high=0.5, size=(2,)).astype(np.float32)
            for agent in env.agents
        }
        obs, rewards, terminations, truncations, infos = env.step(actions)
        env.render()

        # Verify physical SoC bounds [0.10, 0.95] are never violated
        for agent, info in infos.items():
            assert 0.10 - 1e-5 <= info["soc"] <= 0.95 + 1e-5, f"SoC out of bounds for {agent}"

    grid_loads = np.array([step["grid_load_kw"] for step in env.history])
    base_loads = np.array([step["baseline_grid_load_kw"] for step in env.history])
    total_cost = sum(step["total_cost_usd"] for step in env.history)

    print("-" * 88)
    print(f"Episode Complete ({len(env.history)} hours simulated)")
    print(f"  Peak Grid Load (Random Actions) : {np.max(grid_loads):.2f} kW")
    print(f"  Peak Grid Load (No-Control Ref) : {np.max(base_loads):.2f} kW")
    print(f"  Grid Load Variance              : {np.var(grid_loads):.2f} kW^2")
    print(f"  Total 24h Electricity Cost      : ${total_cost:.2f}")
    print("=" * 88)


if __name__ == "__main__":
    print("[1/3] Testing synthetic data generator and CSV loader...")
    test_data_generator_and_csv_loader()
    print("      PASSED.\n")

    print("[2/3] Running PettingZoo official parallel_api_test...")
    test_pettingzoo_parallel_api_compliance()
    print("      PASSED.\n")

    print("[3/3] Running 24-hour multi-agent diagnostic rollout...")
    run_24h_diagnostic_rollout()