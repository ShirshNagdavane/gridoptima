# File: backend/db/influx_client.py
"""
InfluxDB v2 Time-Series Writer & Reader for GridOptima.

Writes one point per simulation step per agent:
- Measurement: "der_simulation"
- Tags: run_id, agent_id, policy
- Fields: power, battery_soc, price, grid_load, action, action_flex, reward, solar_kw, demand_kw
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import os
from typing import Any, Dict, List, Optional

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

logger = logging.getLogger("gridoptima.influx")


class InfluxLogger:
    """
    Time-series persistence manager for simulation steps.
    Writes to InfluxDB v2 when reachable and mirrors all step points in memory
    for fast fallback queries and zero-dependency unit testing.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        token: Optional[str] = None,
        org: Optional[str] = None,
        bucket: Optional[str] = None,
    ) -> None:
        self.url = url or os.getenv("INFLUXDB_URL", "http://localhost:8086")
        self.token = token or os.getenv("INFLUXDB_TOKEN", "gridoptima-secret-token")
        self.org = org or os.getenv("INFLUXDB_ORG", "gridoptima-org")
        self.bucket = bucket or os.getenv("INFLUXDB_BUCKET", "gridoptima-bucket")

        self.client: Optional[InfluxDBClient] = None
        self.write_api: Any = None
        self.query_api: Any = None
        self.is_connected: bool = False

        # In-memory mirror: run_id -> list of point dicts
        self._memory_points: Dict[str, List[Dict[str, Any]]] = {}
        self._connect()

    def _connect(self) -> None:
        """Attempts to connect and ping the InfluxDB v2 server."""
        try:
            client = InfluxDBClient(
                url=self.url,
                token=self.token,
                org=self.org,
                timeout=1500,
            )
            if client.ping():
                self.client = client
                self.write_api = client.write_api(write_options=SYNCHRONOUS)
                self.query_api = client.query_api()
                self.is_connected = True
                logger.info("Connected to InfluxDB at %s (bucket=%s)", self.url, self.bucket)
            else:
                client.close()
                self.is_connected = False
        except Exception as exc:
            logger.debug("InfluxDB offline (%s). Using in-memory time-series mirror.", exc)
            self.is_connected = False

    def write_simulation_step(
        self,
        run_id: str,
        policy_name: str,
        step_index: int,
        agents_info: Dict[str, Dict[str, Any]],
        actions: Dict[str, Any],
        base_timestamp: Optional[datetime] = None,
    ) -> int:
        """
        Logs one data point per DER agent for the current simulation step.
        Required schema:
          tags = run_id, agent_id
          fields = power, battery_soc, price, grid_load, action, reward
        """
        if run_id not in self._memory_points:
            self._memory_points[run_id] = []

        start_ts = base_timestamp or datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        point_time = start_ts + timedelta(hours=int(step_index))

        influx_points: List[Point] = []
        written_count = 0

        for agent_id, info in agents_info.items():
            raw_act = actions.get(agent_id, [0.0, 0.0])
            act_batt = float(raw_act[0]) if len(raw_act) > 0 else 0.0
            act_flex = float(raw_act[1]) if len(raw_act) > 1 else 0.0

            record = {
                "measurement": "der_simulation",
                "timestamp": point_time.isoformat(),
                "step": int(step_index),
                "tags": {
                    "run_id": str(run_id),
                    "agent_id": str(agent_id),
                    "policy": str(policy_name),
                },
                "fields": {
                    "power": float(info["net_load_kw"]),
                    "battery_soc": float(info["soc"]),
                    "price": float(info["price"]),
                    "grid_load": float(info["grid_load_kw"]),
                    "action": act_batt,
                    "action_flex": act_flex,
                    "reward": float(info["reward"]),
                    "battery_kw": float(info["battery_kw"]),
                    "solar_kw": float(info["solar_kw"]),
                    "demand_kw": float(info["base_demand_kw"]),
                },
            }
            self._memory_points[run_id].append(record)
            written_count += 1

            if self.is_connected and self.write_api is not None:
                pt = (
                    Point("der_simulation")
                    .tag("run_id", str(run_id))
                    .tag("agent_id", str(agent_id))
                    .tag("policy", str(policy_name))
                    .field("power", float(info["net_load_kw"]))
                    .field("battery_soc", float(info["soc"]))
                    .field("price", float(info["price"]))
                    .field("grid_load", float(info["grid_load_kw"]))
                    .field("action", act_batt)
                    .field("action_flex", act_flex)
                    .field("reward", float(info["reward"]))
                    .field("battery_kw", float(info["battery_kw"]))
                    .field("solar_kw", float(info["solar_kw"]))
                    .field("demand_kw", float(info["base_demand_kw"]))
                    .time(point_time, WritePrecision.S)
                )
                influx_points.append(pt)

        if self.is_connected and self.write_api is not None and influx_points:
            try:
                self.write_api.write(bucket=self.bucket, org=self.org, record=influx_points)
            except Exception as exc:
                logger.warning("InfluxDB write failed for run %s: %s", run_id, exc)
                self.is_connected = False

        return written_count

    def query_run_points(self, run_id: str, agent_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Returns all logged time-series points for a given run_id (optionally filtered by agent_id).
        """
        points = self._memory_points.get(run_id, [])
        if points:
            if agent_id is not None:
                return [p for p in points if p["tags"]["agent_id"] == agent_id]
            return list(points)

        # If not in local memory cache and InfluxDB is connected, query via Flux
        if self.is_connected and self.query_api is not None:
            agent_filter = f' and r["agent_id"] == "{agent_id}"' if agent_id else ""
            flux = f'''
            from(bucket: "{self.bucket}")
              |> range(start: 2025-01-01T00:00:00Z)
              |> filter(fn: (r) => r["_measurement"] == "der_simulation")
              |> filter(fn: (r) => r["run_id"] == "{run_id}"{agent_filter})
              |> pivot(rowKey:["_time", "agent_id"], columnKey: ["_field"], valueColumn: "_value")
            '''
            try:
                tables = self.query_api.query(flux, org=self.org)
                results: List[Dict[str, Any]] = []
                for table in tables:
                    for rec in table.records:
                        vals = rec.values
                        results.append(
                            {
                                "measurement": "der_simulation",
                                "timestamp": vals.get("_time").isoformat() if vals.get("_time") else "",
                                "tags": {
                                    "run_id": str(vals.get("run_id", run_id)),
                                    "agent_id": str(vals.get("agent_id", "")),
                                    "policy": str(vals.get("policy", "")),
                                },
                                "fields": {
                                    "power": float(vals.get("power", 0.0)),
                                    "battery_soc": float(vals.get("battery_soc", 0.0)),
                                    "price": float(vals.get("price", 0.0)),
                                    "grid_load": float(vals.get("grid_load", 0.0)),
                                    "action": float(vals.get("action", 0.0)),
                                    "reward": float(vals.get("reward", 0.0)),
                                },
                            }
                        )
                return results
            except Exception as exc:
                logger.warning("InfluxDB query failed for run %s: %s", run_id, exc)

        return []

    def close(self) -> None:
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass
