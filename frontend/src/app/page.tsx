
"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Activity,
  Award,
  BarChart3,
  BatteryCharging,
  Cpu,
  Database,
  Flame,
  Layers,
  Play,
  PlusCircle,
  Radio,
  RefreshCw,
  Sliders,
  Square,
  TrendingDown,
  Zap,
} from "lucide-react";
import Preloader from "@/components/Preloader";
import MicrogridTopology from "@/components/MicrogridTopology";
import {
  AgentSocChart,
  BenchmarkBarChart,
  LiveGridLoadChart,
  TrainingCurvesChart,
} from "@/components/D3Charts";
import {
  MethodComparisonEntry,
  PolicyType,
  PriceProfileType,
  RunMetricsSummary,
  Scenario,
  SeasonType,
  SimulationStepRecord,
  TrainingCurvesPayload,
} from "@/types/grid";

const API_BASE = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/+$/, "");
const WS_BASE = (
  process.env.NEXT_PUBLIC_WS_URL || "wss://gridoptima-212q.onrender.com"
).replace(/\/+$/, "");

type ActiveTab = "live_grid" | "agent_panel" | "results" | "scenario_form";

export default function GridOptimaDashboard() {
  const [bootComplete, setBootComplete] = useState(false);
  const [activeTab, setActiveTab] = useState<ActiveTab>("live_grid");

  // Backend data state
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>("scen_default_1");
  const [selectedPolicy, setSelectedPolicy] = useState<PolicyType>("mappo");
  const [stepDelayMs, setStepDelayMs] = useState<number>(110);

  // Live simulation state
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [runStatus, setRunStatus] = useState<string>("idle");
  const [liveHistory, setLiveHistory] = useState<SimulationStepRecord[]>([]);
  const [liveMetrics, setLiveMetrics] = useState<RunMetricsSummary | null>(null);
  const [influxConnected, setInfluxConnected] = useState<boolean>(false);
  const [apiOnline, setApiOnline] = useState<boolean>(true);

  // Evaluation & Training curves state
  const [comparison, setComparison] = useState<Record<string, MethodComparisonEntry> | null>(
    null
  );
  const [trainingCurves, setTrainingCurves] = useState<TrainingCurvesPayload | null>(null);

  // Scenario Form state
  const [formName, setFormName] = useState("Custom Monsoon EV Microgrid (6 DERs)");
  const [formAgents, setFormAgents] = useState(6);
  const [formSeason, setFormSeason] = useState<SeasonType>("summer");
  const [formTariff, setFormTariff] = useState<PriceProfileType>("tou_standard");
  const [formNoise, setFormNoise] = useState(0.06);
  const [formCreating, setFormCreating] = useState(false);

  const wsRef = useRef<WebSocket | null>(null);

  // Fetch initial scenarios, comparison benchmarks, and training curves
  const fetchDashboardData = useCallback(async () => {
    try {
      const [healthRes, scenRes, compRes, curvesRes] = await Promise.all([
        fetch(`${API_BASE}/api/health`),
        fetch(`${API_BASE}/api/scenarios`),
        fetch(`${API_BASE}/api/comparison`),
        fetch(`${API_BASE}/api/training-curves`),
      ]);

      if (healthRes.ok) {
        const h = await healthRes.json();
        setInfluxConnected(Boolean(h.influxdb_connected));
        setApiOnline(true);
      }
      if (scenRes.ok) {
        const scenList: Scenario[] = await scenRes.json();
        setScenarios(scenList);
        if (scenList.length > 0 && !scenList.some((s) => s.scenario_id === selectedScenarioId)) {
          setSelectedScenarioId(scenList[0].scenario_id);
        }
      }
      if (compRes.ok) {
        const compJson = await compRes.json();
        setComparison(compJson.results);
        // Pre-populate live chart with MAPPO sample trajectory so dashboard looks rich immediately
        const mappoSample = compJson.results?.mappo?.sample_trajectory;
        if (mappoSample && liveHistory.length === 0) {
          setLiveHistory(mappoSample);
        }
      }
      if (curvesRes.ok) {
        const curvesJson = await curvesRes.json();
        setTrainingCurves(curvesJson);
      }
    } catch {
      setApiOnline(false);
    }
  }, [selectedScenarioId, liveHistory.length]);

  useEffect(() => {
    fetchDashboardData();
    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, [fetchDashboardData]);

  // Start a live simulation via FastAPI + stream steps over WebSocket
  const handleStartSimulation = async () => {
    try {
      if (wsRef.current) {
        wsRef.current.close();
      }
      setLiveHistory([]);
      setLiveMetrics(null);
      setRunStatus("running");

      const res = await fetch(`${API_BASE}/api/simulations/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario_id: selectedScenarioId,
          policy: selectedPolicy,
          step_delay_ms: stepDelayMs,
          episode_seed: 1000,
        }),
      });

      if (!res.ok) throw new Error("Failed to start simulation");
      const data = await res.json();
      setActiveRunId(data.run_id);

      const ws = new WebSocket(`${WS_BASE}/ws/simulation/${data.run_id}`);
      wsRef.current = ws;

      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "step") {
          setLiveHistory((prev) => {
            const filtered = prev.filter((item) => item.step !== msg.data.step);
            return [...filtered, msg.data].sort((a, b) => a.step - b.step);
          });
        } else if (msg.type === "completed") {
          setRunStatus("completed");
          setLiveMetrics(msg.metrics);
        } else if (msg.type === "stopped") {
          setRunStatus("stopped");
        }
      };

      ws.onerror = () => {
        setRunStatus("failed");
      };
    } catch {
      setRunStatus("failed");
    }
  };

  const handleStopSimulation = async () => {
    if (!activeRunId) return;
    try {
      await fetch(`${API_BASE}/api/simulations/${activeRunId}/stop`, {
        method: "POST",
      });
      if (wsRef.current) wsRef.current.close();
      setRunStatus("stopped");
    } catch {
      // Ignore stop error
    }
  };

  const handleCreateScenario = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormCreating(true);
    try {
      const res = await fetch(`${API_BASE}/api/scenarios`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: formName,
          num_agents: formAgents,
          horizon_hours: 24,
          season: formSeason,
          price_profile: formTariff,
          noise_std: formNoise,
          seed: 42,
        }),
      });
      if (res.ok) {
        const created: Scenario = await res.json();
        setScenarios((prev) => [...prev, created]);
        setSelectedScenarioId(created.scenario_id);
        setActiveTab("live_grid");
      }
    } finally {
      setFormCreating(false);
    }
  };

  const currentScenario =
    scenarios.find((s) => s.scenario_id === selectedScenarioId) ?? scenarios[0] ?? null;
  const latestStep = liveHistory[liveHistory.length - 1] ?? null;

  // Derived KPI metrics from either completed run or benchmark cache
  const activeBenchmark = comparison?.[selectedPolicy] ?? comparison?.mappo ?? null;
  const kpiPeakKw = liveMetrics?.peak_load_kw ?? activeBenchmark?.peak_load_kw ?? 9.17;
  const kpiPeakRed =
    liveMetrics?.peak_reduction_pct ?? activeBenchmark?.peak_reduction_pct ?? 51.3;
  const kpiCostUsd = liveMetrics?.total_cost_usd ?? activeBenchmark?.total_cost_usd ?? 11.19;
  const kpiCostRed =
    liveMetrics?.cost_reduction_pct ?? activeBenchmark?.cost_reduction_pct ?? 67.8;
  const kpiVarKw2 =
    liveMetrics?.load_variance_kw2 ?? activeBenchmark?.load_variance_kw2 ?? 21.21;
  const kpiVarRed =
    liveMetrics?.variance_reduction_pct ?? activeBenchmark?.variance_reduction_pct ?? 77.8;
  const kpiCycles =
    liveMetrics?.mean_battery_cycles ?? activeBenchmark?.mean_battery_cycles ?? 1.031;

  return (
    <>
      {!bootComplete && <Preloader onComplete={() => setBootComplete(true)} />}

      <div className="min-h-screen pb-16">
        {/* TOP TELEMETRY NAVBAR */}
        <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-obsidian/85 backdrop-blur-xl">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
            {/* Brand Logo */}
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-volt/40 bg-volt/10 shadow-volt-glow">
                <Zap className="h-5 w-5 text-volt" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-display text-xl font-extrabold tracking-tight text-white">
                    GRID<span className="text-volt">OPTIMA</span>
                  </span>
                  <span className="rounded-md border border-volt/30 bg-volt/10 px-2 py-0.5 font-mono text-[10px] font-semibold text-volt">
                    CTDE MAPPO
                  </span>
                </div>
                <p className="text-[11px] text-slate-400">
                  Multi-Agent RL Distributed Energy Resource Scheduling
                </p>
              </div>
            </div>

            {/* Navigation Tabs */}
            <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-carbon/90 p-1">
              {[
                { id: "live_grid", label: "Live Grid View", icon: Activity },
                { id: "agent_panel", label: "DER Agent Panel", icon: BatteryCharging },
                { id: "results", label: "RL Benchmarks & Curves", icon: BarChart3 },
                { id: "scenario_form", label: "Scenario Studio", icon: Sliders },
              ].map((tab) => {
                const Icon = tab.icon;
                const isActive = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setActiveTab(tab.id as ActiveTab)}
                    className={`relative flex items-center gap-2 rounded-lg px-3.5 py-1.5 text-xs font-medium transition-colors ${
                      isActive ? "text-white font-semibold" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {isActive && (
                      <motion.div
                        layoutId="activeTabPill"
                        className="absolute inset-0 rounded-lg bg-gradient-to-r from-indigo-500 via-violet-500 to-sky-400 shadow-volt-glow"
                        transition={{ type: "spring", stiffness: 380, damping: 30 }}
                      />
                    )}
                    <Icon className="relative z-10 h-3.5 w-3.5" />
                    <span className="relative z-10">{tab.label}</span>
                  </button>
                );
              })}
            </nav>

            {/* System Telemetry Status Pill */}
            <div className="flex items-center gap-3 font-mono text-xs">
              <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-carbon px-3 py-1.5">
                <span
                  className={`h-2 w-2 rounded-full ${
                    apiOnline ? "bg-volt animate-ping" : "bg-crimson"
                  }`}
                />
                <span className="text-slate-300">
                  {apiOnline ? "FASTAPI ONLINE" : "API OFFLINE"}
                </span>
              </div>
              <div className="hidden sm:flex items-center gap-1.5 rounded-lg border border-slate-800 bg-carbon px-3 py-1.5">
                <Database className="h-3.5 w-3.5 text-cyan" />
                <span className="text-slate-400">
                  {influxConnected ? "INFLUXDB LIVE" : "TS-MIRROR ACTIVE"}
                </span>
              </div>
            </div>
          </div>
        </header>

        {/* MAIN CONTAINER */}
        <main className="mx-auto max-w-7xl px-4 pt-6 sm:px-6">
          {/* SIMULATION CONTROL BAR */}
          <motion.section
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            className="mb-6 rounded-2xl border border-slate-800/90 bg-carbon/90 p-4 shadow-xl backdrop-blur-xl"
          >
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
              {/* Scenario Picker */}
              <div className="lg:col-span-4">
                <label className="block font-mono text-[10px] uppercase tracking-wider text-slate-400 mb-1">
                  ACTIVE MICROGRID SCENARIO
                </label>
                <select
                  value={selectedScenarioId}
                  onChange={(e) => setSelectedScenarioId(e.target.value)}
                  className="w-full rounded-xl border border-slate-700/80 bg-obsidian px-3 py-2 text-xs text-white focus:border-volt focus:outline-none"
                >
                  {scenarios.map((s) => (
                    <option key={s.scenario_id} value={s.scenario_id}>
                      {s.name} ({s.num_agents} DERs • {s.season.toUpperCase()} • {s.price_profile})
                    </option>
                  ))}
                </select>
              </div>

              {/* Control Policy Picker */}
              <div className="lg:col-span-3">
                <label className="block font-mono text-[10px] uppercase tracking-wider text-slate-400 mb-1">
                  CONTROL POLICY (INFERENCE)
                </label>
                <select
                  value={selectedPolicy}
                  onChange={(e) => setSelectedPolicy(e.target.value as PolicyType)}
                  className="w-full rounded-xl border border-slate-700/80 bg-obsidian px-3 py-2 text-xs font-mono text-volt focus:border-volt focus:outline-none"
                >
                  <option value="mappo">MAPPO (Centralized Critic • CTDE)</option>
                  <option value="independent_ppo">Independent PPO (Local Critic)</option>
                  <option value="rule_based_tou">Rule-Based ToU Heuristic</option>
                  <option value="no_control">No-Control Baseline</option>
                </select>
              </div>

              {/* Stream Speed Slider */}
              <div className="lg:col-span-2">
                <label className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-slate-400 mb-1">
                  <span>STEP DELAY</span>
                  <span className="text-cyan">{stepDelayMs} ms</span>
                </label>
                <input
                  type="range"
                  min={20}
                  max={400}
                  step={20}
                  value={stepDelayMs}
                  onChange={(e) => setStepDelayMs(Number(e.target.value))}
                  className="w-full accent-indigo-400 cursor-pointer"
                />
              </div>

              {/* Launch / Stop Live Simulation Buttons */}
              <div className="lg:col-span-3 flex items-center justify-end gap-2">
                {runStatus === "running" ? (
                  <button
                    onClick={handleStopSimulation}
                    className="flex w-full sm:w-auto items-center justify-center gap-2 rounded-xl border border-crimson/50 bg-crimson/15 px-5 py-2.5 text-xs font-bold text-crimson hover:bg-crimson/25 transition"
                  >
                    <Square className="h-4 w-4 fill-current" />
                    STOP STREAM ({liveHistory.length}/24h)
                  </button>
                ) : (
                  <button
                    onClick={handleStartSimulation}
                    className="flex w-full sm:w-auto items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 via-violet-500 to-sky-400 px-5 py-2.5 text-xs font-bold text-white shadow-volt-glow hover:brightness-110 transition"
                  >
                    <Play className="h-4 w-4 fill-current" />
                    STREAM 24H SIMULATION
                  </button>
                )}
              </div>
            </div>
          </motion.section>

          {/* EXECUTIVE KPI METRIC CARDS */}
          <section className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[
              {
                title: "PEAK TRANSFORMER LOAD",
                value: `${kpiPeakKw.toFixed(2)} kW`,
                badge: `${kpiPeakRed >= 0 ? "-" : "+"}${Math.abs(kpiPeakRed).toFixed(1)}% vs Baseline`,
                sub: "Shaves evening 19:00 EV + AC spike",
                icon: TrendingDown,
                accent: "text-volt",
                border: "border-volt/30",
              },
              {
                title: "24H TOTAL GRID COST",
                value: `$${kpiCostUsd.toFixed(2)}`,
                badge: `${kpiCostRed >= 0 ? "-" : "+"}${Math.abs(kpiCostRed).toFixed(1)}% Bill Saved`,
                sub: "Solar self-soak + peak arbitrage",
                icon: Zap,
                accent: "text-cyan",
                border: "border-cyan/30",
              },
              {
                title: "GRID LOAD VARIANCE",
                value: `${kpiVarKw2.toFixed(2)} kW²`,
                badge: `-${Math.abs(kpiVarRed).toFixed(1)}% Variance`,
                sub: "Eliminates synchronized rebound peaks",
                icon: Activity,
                accent: "text-amber",
                border: "border-amber/30",
              },
              {
                title: "BATTERY CYCLES (EFC)",
                value: `${kpiCycles.toFixed(3)} EFC`,
                badge: `${currentScenario?.num_agents ?? 4} Cooperative DERs`,
                sub: "Equivalent Full Cycles per 24h",
                icon: BatteryCharging,
                accent: "text-purple-400",
                border: "border-purple-500/30",
              },
            ].map((card, i) => {
              const Icon = card.icon;
              return (
                <motion.div
                  key={card.title}
                  initial={{ opacity: 0, y: 14 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.06 }}
                  className={`rounded-2xl border ${card.border} bg-carbon/90 p-4 backdrop-blur-xl`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                      {card.title}
                    </span>
                    <Icon className={`h-4 w-4 ${card.accent}`} />
                  </div>
                  <div className="mt-2 flex items-baseline justify-between">
                    <span className="font-mono text-2xl font-extrabold text-white">
                      {card.value}
                    </span>
                    <span
                      className={`rounded-full bg-slate-900 px-2.5 py-0.5 font-mono text-[10px] font-semibold ${card.accent}`}
                    >
                      {card.badge}
                    </span>
                  </div>
                  <p className="mt-1.5 text-[11px] text-slate-400">{card.sub}</p>
                </motion.div>
              );
            })}
          </section>

          {/* TAB CONTENT VIEWS */}
          <AnimatePresence mode="wait">
            {/* TAB 1: LIVE GRID VIEW */}
            {activeTab === "live_grid" && (
              <motion.div
                key="tab-live-grid"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-6"
              >
                <LiveGridLoadChart
                  history={liveHistory}
                  horizonHours={currentScenario?.horizon_hours ?? 24}
                />

                <MicrogridTopology
                  agentSpecs={currentScenario?.agent_specs ?? []}
                  currentStepData={latestStep}
                />
              </motion.div>
            )}

            {/* TAB 2: DER AGENT PANEL */}
            {activeTab === "agent_panel" && (
              <motion.div
                key="tab-agent-panel"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-6"
              >
                <AgentSocChart history={liveHistory} />

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {(currentScenario?.agent_specs ?? []).map((spec) => {
                    const st = latestStep?.agents?.[spec.agent_id];
                    const socPct = (st?.soc ?? spec.initial_soc) * 100;
                    const actBatt = st?.action?.[0] ?? 0;
                    const actFlex = st?.action?.[1] ?? 0;

                    return (
                      <div
                        key={spec.agent_id}
                        className="rounded-2xl border border-slate-800 bg-carbon/90 p-5"
                      >
                        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                          <div>
                            <span className="font-mono text-sm font-bold uppercase text-volt">
                              {spec.agent_id}
                            </span>
                            <h4 className="font-display text-base font-bold text-white capitalize">
                              {spec.der_type.replace(/_/g, " ")}
                            </h4>
                          </div>
                          <div className="text-right font-mono text-xs">
                            <span className="text-slate-400 block">CAPACITY</span>
                            <span className="text-white font-bold">
                              {spec.battery_capacity_kwh} kWh (±{spec.max_charge_kw} kW)
                            </span>
                          </div>
                        </div>

                        <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono text-xs">
                          <div className="rounded-xl bg-obsidian p-2.5 border border-slate-800/80">
                            <span className="text-slate-500 text-[10px] block">STATE OF CHARGE</span>
                            <span className="text-volt text-base font-bold">
                              {socPct.toFixed(1)}%
                            </span>
                          </div>
                          <div className="rounded-xl bg-obsidian p-2.5 border border-slate-800/80">
                            <span className="text-slate-500 text-[10px] block">BATTERY POWER</span>
                            <span className="text-cyan text-base font-bold">
                              {(st?.battery_kw ?? 0).toFixed(2)} kW
                            </span>
                          </div>
                          <div className="rounded-xl bg-obsidian p-2.5 border border-slate-800/80">
                            <span className="text-slate-500 text-[10px] block">ACTOR a_batt</span>
                            <span className="text-white text-base font-bold">
                              {actBatt.toFixed(2)}
                            </span>
                          </div>
                          <div className="rounded-xl bg-obsidian p-2.5 border border-slate-800/80">
                            <span className="text-slate-500 text-[10px] block">ACTOR a_flex</span>
                            <span className="text-amber text-base font-bold">
                              {actFlex.toFixed(2)}
                            </span>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </motion.div>
            )}

            {/* TAB 3: RL BENCHMARKS & TRAINING CURVES */}
            {activeTab === "results" && (
              <motion.div
                key="tab-results"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="space-y-6"
              >
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <TrainingCurvesChart curves={trainingCurves} />
                  <BenchmarkBarChart comparison={comparison} />
                </div>

                {/* Full Quantitative Comparison Table */}
                <div className="overflow-hidden rounded-2xl border border-slate-800/90 bg-carbon/90 p-5">
                  <div className="mb-4 flex items-center justify-between">
                    <div>
                      <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-volt">
                        QUANTITATIVE EVALUATION TABLE (5 UNSEEN TEST DAYS)
                      </span>
                      <h3 className="font-display text-lg font-bold text-white">
                        Baseline Controllers vs. Independent PPO vs. Cooperative MAPPO
                      </h3>
                    </div>
                    <Award className="h-6 w-6 text-volt" />
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left font-mono text-xs">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="py-3 px-4">METHOD / POLICY</th>
                          <th className="py-3 px-4">PEAK LOAD (kW)</th>
                          <th className="py-3 px-4">TOTAL 24H COST ($)</th>
                          <th className="py-3 px-4">LOAD VARIANCE (kW²)</th>
                          <th className="py-3 px-4">BATTERY CYCLES (EFC)</th>
                          <th className="py-3 px-4">COOPERATIVE REWARD</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {comparison &&
                          Object.values(comparison).map((row) => {
                            const isMappo = row.policy_name === "mappo";
                            return (
                              <tr
                                key={row.policy_name}
                                className={
                                  isMappo
                                    ? "bg-volt/10 text-white font-semibold"
                                    : "text-slate-300"
                                }
                              >
                                <td className="py-3.5 px-4 uppercase">
                                  <span className="flex items-center gap-2">
                                    {isMappo && (
                                      <span className="h-2 w-2 rounded-full bg-volt" />
                                    )}
                                    {row.policy_name.replace(/_/g, " ")}
                                  </span>
                                </td>
                                <td className="py-3.5 px-4">
                                  {row.peak_load_kw.toFixed(2)} kW{" "}
                                  {row.peak_reduction_pct !== undefined &&
                                    row.policy_name !== "no_control" && (
                                      <span className="text-volt text-[11px]">
                                        (-{row.peak_reduction_pct.toFixed(1)}%)
                                      </span>
                                    )}
                                </td>
                                <td className="py-3.5 px-4">
                                  ${row.total_cost_usd.toFixed(2)}{" "}
                                  {row.cost_reduction_pct !== undefined &&
                                    row.policy_name !== "no_control" && (
                                      <span className="text-cyan text-[11px]">
                                        (-{row.cost_reduction_pct.toFixed(1)}%)
                                      </span>
                                    )}
                                </td>
                                <td className="py-3.5 px-4">
                                  {row.load_variance_kw2.toFixed(2)} kW²{" "}
                                  {row.variance_reduction_pct !== undefined &&
                                    row.policy_name !== "no_control" && (
                                      <span className="text-amber text-[11px]">
                                        (-{row.variance_reduction_pct.toFixed(1)}%)
                                      </span>
                                    )}
                                </td>
                                <td className="py-3.5 px-4">
                                  {row.mean_battery_cycles.toFixed(3)}
                                </td>
                                <td className="py-3.5 px-4 text-volt">
                                  {row.total_reward.toFixed(2)}
                                </td>
                              </tr>
                            );
                          })}
                      </tbody>
                    </table>
                  </div>
                </div>
              </motion.div>
            )}

            {/* TAB 4: SCENARIO BUILDER FORM */}
            {activeTab === "scenario_form" && (
              <motion.div
                key="tab-scenario-form"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="mx-auto max-w-2xl rounded-2xl border border-slate-800 bg-carbon/90 p-6"
              >
                <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-volt">
                  CUSTOM MICROGRID CONFIGURATION
                </span>
                <h3 className="font-display text-xl font-bold text-white mt-1">
                  Create & Simulate New DER Grid Scenario
                </h3>
                <p className="mt-1 text-xs text-slate-400">
                  Scale the number of cooperative agents, switch seasonal solar irradiance, or
                  test Critical Peak Pricing.
                </p>

                <form onSubmit={handleCreateScenario} className="mt-5 space-y-4">
                  <div>
                    <label className="block font-mono text-xs text-slate-300 mb-1">
                      SCENARIO NAME
                    </label>
                    <input
                      type="text"
                      required
                      value={formName}
                      onChange={(e) => setFormName(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-obsidian px-3.5 py-2.5 text-sm text-white focus:border-volt focus:outline-none"
                    />
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="flex justify-between font-mono text-xs text-slate-300 mb-1">
                        <span>NUMBER OF DER AGENTS</span>
                        <span className="text-volt font-bold">{formAgents} Agents</span>
                      </label>
                      <input
                        type="range"
                        min={2}
                        max={12}
                        value={formAgents}
                        onChange={(e) => setFormAgents(Number(e.target.value))}
                        className="w-full accent-indigo-400 cursor-pointer"
                      />
                    </div>

                    <div>
                      <label className="flex justify-between font-mono text-xs text-slate-300 mb-1">
                        <span>CLOUD / LOAD NOISE STD</span>
                        <span className="text-cyan font-bold">{(formNoise * 100).toFixed(0)}%</span>
                      </label>
                      <input
                        type="range"
                        min={0.02}
                        max={0.2}
                        step={0.01}
                        value={formNoise}
                        onChange={(e) => setFormNoise(Number(e.target.value))}
                        className="w-full accent-sky-400 cursor-pointer"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <label className="block font-mono text-xs text-slate-300 mb-1">
                        SEASONAL SOLAR PROFILE
                      </label>
                      <select
                        value={formSeason}
                        onChange={(e) => setFormSeason(e.target.value as SeasonType)}
                        className="w-full rounded-xl border border-slate-700 bg-obsidian px-3.5 py-2.5 text-xs text-white"
                      >
                        <option value="summer">Summer (100% Solar Peak • High AC Load)</option>
                        <option value="winter">Winter (68% Solar • Moderate Load)</option>
                        <option value="monsoon">Monsoon (48% Solar • Heavy Cloud Cover)</option>
                      </select>
                    </div>

                    <div>
                      <label className="block font-mono text-xs text-slate-300 mb-1">
                        ELECTRICITY TARIFF STRUCTURE
                      </label>
                      <select
                        value={formTariff}
                        onChange={(e) => setFormTariff(e.target.value as PriceProfileType)}
                        className="w-full rounded-xl border border-slate-700 bg-obsidian px-3.5 py-2.5 text-xs text-white"
                      >
                        <option value="tou_standard">Standard ToU ($0.08 Off-Peak / $0.32 Peak)</option>
                        <option value="tou_critical_peak">Critical Peak ($0.08 Off-Peak / $0.48 Peak)</option>
                        <option value="flat">Flat Tariff ($0.16/kWh All Day)</option>
                      </select>
                    </div>
                  </div>

                  <button
                    type="submit"
                    disabled={formCreating}
                    className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-volt to-cyan py-3 text-xs font-bold text-white shadow-volt-glow hover:brightness-110 transition"
                  >
                    <PlusCircle className="h-4 w-4" />
                    {formCreating ? "CREATING SCENARIO..." : "REGISTER SCENARIO & LAUNCH"}
                  </button>
                </form>
              </motion.div>
            )}
          </AnimatePresence>
        </main>
      </div>
    </>
  );
}
