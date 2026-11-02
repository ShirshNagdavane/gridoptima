# File: backend/tests/test_phase4.py
"""
Verification & Pytest Suite for Phase 4 (FastAPI + InfluxDB Logging + WebSocket):
1. Health check & startup checkpoint loading verification.
2. Scenario creation & listing (including 6-agent scaling test).
3. Live WebSocket simulation streaming + InfluxDB point schema validation.
4. RL vs Baseline comparison & training curves endpoints.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.main import app


def test_health_and_scenarios_endpoints() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert "mappo" in h_data["loaded_policies"]
        assert "independent_ppo" in h_data["loaded_policies"]

        # Create a custom 6-agent scenario
        create_res = client.post(
            "/api/scenarios",
            json={
                "name": "Winter 6-Agent Microgrid",
                "num_agents": 6,
                "horizon_hours": 24,
                "season": "winter",
                "price_profile": "tou_critical_peak",
                "noise_std": 0.05,
                "seed": 123,
            },
        )
        assert create_res.status_code == 201
        created = create_res.json()
        assert created["num_agents"] == 6
        assert len(created["agent_specs"]) == 6

        list_res = client.get("/api/scenarios")
        assert list_res.status_code == 200
        assert len(list_res.json()) >= 4


def test_simulation_websocket_and_influx_logging() -> None:
    """
    Starts a 24-hour MAPPO simulation, streams all 24 steps over WebSocket,
    and verifies InfluxDB logged all (24 steps * 4 agents = 96) time-series points.
    """
    with TestClient(app) as client:
        start_res = client.post(
            "/api/simulations/start",
            json={
                "scenario_id": "scen_default_1",
                "policy": "mappo",
                "step_delay_ms": 5,
                "episode_seed": 1000,
            },
        )
        assert start_res.status_code == 202
        run_id = start_res.json()["run_id"]

        received_steps = 0
        completed_payload = None

        with client.websocket_connect(f"/ws/simulation/{run_id}") as ws:
            while True:
                msg = ws.receive_json()
                if msg["type"] == "step":
                    received_steps += 1
                    assert "grid_load_kw" in msg["data"]
                    assert "baseline_grid_load_kw" in msg["data"]
                    assert "der_0" in msg["data"]["agents"]
                elif msg["type"] == "completed":
                    completed_payload = msg
                    break

        assert received_steps == 24
        assert completed_payload is not None
        assert completed_payload["metrics"]["peak_reduction_pct"] > 30.0

        # Verify /api/simulations/{run_id}/metrics
        metrics_res = client.get(f"/api/simulations/{run_id}/metrics")
        assert metrics_res.status_code == 200
        m_data = metrics_res.json()
        assert m_data["status"] == "completed"
        assert m_data["influx_points_count"] == 24 * 4  # 96 points (one per step per agent)

        # Verify InfluxDB point tags & fields schema via /timeseries endpoint
        ts_res = client.get(f"/api/simulations/{run_id}/timeseries?agent_id=der_0")
        assert ts_res.status_code == 200
        ts_data = ts_res.json()
        assert ts_data["count"] == 24
        sample_pt = ts_data["points"][0]
        assert sample_pt["tags"]["run_id"] == run_id
        assert sample_pt["tags"]["agent_id"] == "der_0"
        required_fields = {"power", "battery_soc", "price", "grid_load", "action", "reward"}
        assert required_fields.issubset(set(sample_pt["fields"].keys()))


def test_comparison_and_training_curves_endpoints() -> None:
    with TestClient(app) as client:
        comp_res = client.get("/api/comparison")
        assert comp_res.status_code == 200
        c_data = comp_res.json()
        assert "mappo" in c_data["results"]
        assert "no_control" in c_data["results"]

        curves_res = client.get("/api/training-curves")
        assert curves_res.status_code == 200
        curves_data = curves_res.json()
        assert len(curves_data["mappo_reward_curve"]) > 0
        assert len(curves_data["ippo_reward_curve"]) > 0


if __name__ == "__main__":
    print("=" * 92)
    print("GRIDOPTIMA PHASE 4 DIAGNOSTIC: FastAPI + InfluxDB Time-Series Logger + Live WebSocket")
    print("=" * 92)

    print("[1/3] Testing /api/health and /api/scenarios CRUD...")
    test_health_and_scenarios_endpoints()
    print("      PASSED.")

    print("[2/3] Testing live 24-hour MAPPO WebSocket simulation stream & InfluxDB point logging...")
    test_simulation_websocket_and_influx_logging()
    print("      PASSED (24 WebSocket frames streamed, 96 time-series points verified).")

    print("[3/3] Testing /api/comparison and /api/training-curves endpoints...")
    test_comparison_and_training_curves_endpoints()
    print("      PASSED.")
    print("=" * 92)