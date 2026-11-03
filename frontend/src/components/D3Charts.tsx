
"use client";

import React, { useEffect, useRef, useState } from "react";
import * as d3 from "d3";
import {
  MethodComparisonEntry,
  SimulationStepRecord,
  TrainingCurvesPayload,
} from "@/types/grid";

/**
 * 1. LIVE GRID LOAD CHART (RL vs Uncontrolled Baseline + Target Load + ToU Price Overlay)
 */
export function LiveGridLoadChart({
  history,
  horizonHours = 24,
}: {
  history: SimulationStepRecord[];
  horizonHours?: number;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const [hoverStep, setHoverStep] = useState<SimulationStepRecord | null>(null);
  const [dimensions, setDimensions] = useState({ width: 760, height: 340 });

  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(320, entry.contentRect.width);
        setDimensions({ width: w, height: 340 });
      }
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!svgRef.current) return;
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const margin = { top: 24, right: 54, bottom: 38, left: 54 };
    const width = dimensions.width - margin.left - margin.right;
    const height = dimensions.height - margin.top - margin.bottom;

    // SVG Glow Filter for MAPPO curve
    const defs = svg.append("defs");
    const filter = defs.append("filter").attr("id", "voltGlow");
    filter
      .append("feGaussianBlur")
      .attr("stdDeviation", "3.5")
      .attr("result", "coloredBlur");
    const feMerge = filter.append("feMerge");
    feMerge.append("feMergeNode").attr("in", "coloredBlur");
    feMerge.append("feMergeNode").attr("in", "SourceGraphic");

    const areaGrad = defs
      .append("linearGradient")
      .attr("id", "voltAreaGrad")
      .attr("x1", "0")
      .attr("y1", "0")
      .attr("x2", "0")
      .attr("y2", "1");
    areaGrad.append("stop").attr("offset", "0%").attr("stop-color", "#818CF8").attr("stop-opacity", 0.32);
    areaGrad.append("stop").attr("offset", "100%").attr("stop-color", "#818CF8").attr("stop-opacity", 0.0);

    const g = svg
      .append("g")
      .attr("transform", `translate(${margin.left},${margin.top})`);

    const xMax = Math.max(horizonHours - 1, history.length > 0 ? d3.max(history, (d) => d.step)! : 23);
    const x = d3.scaleLinear().domain([0, xMax]).range([0, width]);

    const allLoads = history.flatMap((d) => [
      d.grid_load_kw,
      d.baseline_grid_load_kw,
      d.target_grid_load_kw,
    ]);
    const yMin = Math.min(-18, d3.min(allLoads) ?? -10);
    const yMax = Math.max(24, (d3.max(allLoads) ?? 20) * 1.15);
    const y = d3.scaleLinear().domain([yMin, yMax]).nice().range([height, 0]);

    const yPrice = d3.scaleLinear().domain([0, 0.55]).range([height, 0]);

    // Evening Peak Tariff Shading (Hours 17:00 - 22:00)
    if (xMax >= 17) {
      const peakStart = x(17);
      const peakEnd = x(Math.min(22, xMax));
      g.append("rect")
        .attr("x", peakStart)
        .attr("y", 0)
        .attr("width", Math.max(0, peakEnd - peakStart))
        .attr("height", height)
        .attr("fill", "rgba(245, 158, 11, 0.07)");

      g.append("text")
        .attr("x", peakStart + 6)
        .attr("y", 14)
        .attr("fill", "#F59E0B")
        .attr("font-size", "10px")
        .attr("font-family", "monospace")
        .text("PEAK TARIFF ZONE (17h-22h)");
    }

    // Horizontal Grid Lines
    g.append("g")
      .attr("class", "grid")
      .call(
        d3
          .axisLeft(y)
          .ticks(6)
          .tickSize(-width)
          .tickFormat(() => "")
      )
      .call((gEl) => gEl.select(".domain").remove())
      .call((gEl) =>
        gEl
          .selectAll("line")
          .attr("stroke", "rgba(148, 163, 184, 0.1)")
          .attr("stroke-dasharray", "3,3")
      );

    // Zero Net-Load Reference Line
    if (yMin < 0 && yMax > 0) {
      g.append("line")
        .attr("x1", 0)
        .attr("x2", width)
        .attr("y1", y(0))
        .attr("y2", y(0))
        .attr("stroke", "rgba(148, 163, 184, 0.3)")
        .attr("stroke-width", 1);
    }

    // Axes
    g.append("g")
      .attr("transform", `translate(0,${height})`)
      .call(
        d3
          .axisBottom(x)
          .ticks(Math.min(12, xMax))
          .tickFormat((d) => `${Number(d)}:00`)
      )
      .attr("color", "#64748B")
      .selectAll("text")
      .attr("font-family", "monospace")
      .attr("font-size", "11px");

    g.append("g")
      .call(d3.axisLeft(y).ticks(6).tickFormat((d) => `${d} kW`))
      .attr("color", "#64748B")
      .selectAll("text")
      .attr("font-family", "monospace")
      .attr("font-size", "11px");

    g.append("g")
      .attr("transform", `translate(${width},0)`)
      .call(
        d3
          .axisRight(yPrice)
          .ticks(5)
          .tickFormat((d) => `$${Number(d).toFixed(2)}`)
      )
      .attr("color", "#F59E0B")
      .selectAll("text")
      .attr("font-family", "monospace")
      .attr("font-size", "10px");

    if (history.length === 0) return;

    // Target Flat Grid Load Line
    const targetLoad = history[0].target_grid_load_kw;
    g.append("line")
      .attr("x1", 0)
      .attr("x2", width)
      .attr("y1", y(targetLoad))
      .attr("y2", y(targetLoad))
      .attr("stroke", "#38BDF8")
      .attr("stroke-width", 1.5)
      .attr("stroke-dasharray", "6,4");

    g.append("text")
      .attr("x", 8)
      .attr("y", y(targetLoad) - 6)
      .attr("fill", "#38BDF8")
      .attr("font-family", "monospace")
      .attr("font-size", "10px")
      .text(`TARGET FLAT LOAD (${targetLoad.toFixed(1)} kW)`);

    // ToU Price Step Curve
    const priceLine = d3
      .line<SimulationStepRecord>()
      .x((d) => x(d.step))
      .y((d) => yPrice(d.price))
      .curve(d3.curveStepAfter);

    g.append("path")
      .datum(history)
      .attr("fill", "none")
      .attr("stroke", "rgba(245, 158, 11, 0.45)")
      .attr("stroke-width", 1.5)
      .attr("d", priceLine);

    // Uncontrolled Baseline Curve (Crimson Dashed)
    const baselineLine = d3
      .line<SimulationStepRecord>()
      .x((d) => x(d.step))
      .y((d) => y(d.baseline_grid_load_kw))
      .curve(d3.curveMonotoneX);

    g.append("path")
      .datum(history)
      .attr("fill", "none")
      .attr("stroke", "#F43F5E")
      .attr("stroke-width", 2)
      .attr("stroke-dasharray", "5,4")
      .attr("d", baselineLine);

    // RL Load Area & Glowing Curve
    const rlArea = d3
      .area<SimulationStepRecord>()
      .x((d) => x(d.step))
      .y0(y(0))
      .y1((d) => y(d.grid_load_kw))
      .curve(d3.curveMonotoneX);

    g.append("path")
      .datum(history)
      .attr("fill", "url(#voltAreaGrad)")
      .attr("d", rlArea);

    const rlLine = d3
      .line<SimulationStepRecord>()
      .x((d) => x(d.step))
      .y((d) => y(d.grid_load_kw))
      .curve(d3.curveMonotoneX);

    g.append("path")
      .datum(history)
      .attr("fill", "none")
      .attr("stroke", "#818CF8")
      .attr("stroke-width", 2.8)
      .attr("filter", "url(#voltGlow)")
      .attr("d", rlLine);

    // Data Points on RL Curve
    g.selectAll(".rl-dot")
      .data(history)
      .enter()
      .append("circle")
      .attr("cx", (d) => x(d.step))
      .attr("cy", (d) => y(d.grid_load_kw))
      .attr("r", 3.5)
      .attr("fill", "#06070B")
      .attr("stroke", "#818CF8")
      .attr("stroke-width", 2);

    // Interactive Hover Overlay
    const overlay = g
      .append("rect")
      .attr("width", width)
      .attr("height", height)
      .attr("fill", "transparent")
      .style("cursor", "crosshair");

    overlay.on("mousemove", (event) => {
      const [mx] = d3.pointer(event);
      const hoveredStepVal = Math.round(x.invert(mx));
      const match = history.find((h) => h.step === hoveredStepVal);
      if (match) setHoverStep(match);
    });

    overlay.on("mouseleave", () => setHoverStep(null));
  }, [history, dimensions, horizonHours]);

  const activeInfo = hoverStep ?? history[history.length - 1] ?? null;

  return (
    <div
      ref={containerRef}
      className="relative rounded-2xl border border-slate-800/90 bg-carbon/90 p-5 backdrop-blur-xl"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-volt">
            D3.JS REAL-TIME GRID TELEMETRY
          </span>
          <h3 className="font-display text-lg font-bold text-white">
            Aggregate Transformer Load: Cooperative RL vs. Uncontrolled Baseline
          </h3>
        </div>

        {/* Live Legend */}
        <div className="flex flex-wrap items-center gap-4 text-xs font-mono">
          <span className="flex items-center gap-1.5 text-volt">
            <span className="h-2.5 w-2.5 rounded-full bg-volt shadow-volt-glow" />
            Cooperative RL Load (kW)
          </span>
          <span className="flex items-center gap-1.5 text-crimson">
            <span className="h-0.5 w-4 border-b-2 border-dashed border-crimson" />
            No-Control Baseline (kW)
          </span>
          <span className="flex items-center gap-1.5 text-amber">
            <span className="h-2 w-2 rounded-sm bg-amber/60" />
            ToU Price ($/kWh)
          </span>
        </div>
      </div>

      {/* Live Hover / Latest Step HUD Strip */}
      {activeInfo && (
        <div className="mb-3 grid grid-cols-2 sm:grid-cols-5 gap-2 rounded-xl border border-slate-800 bg-obsidian/90 px-3.5 py-2 font-mono text-xs">
          <div>
            <span className="text-slate-500 block text-[10px]">HOUR</span>
            <span className="text-white font-bold">
              {String(Math.floor(activeInfo.hour)).padStart(2, "0")}:00 (Step {activeInfo.step})
            </span>
          </div>
          <div>
            <span className="text-slate-500 block text-[10px]">RL GRID LOAD</span>
            <span className="text-volt font-bold">{activeInfo.grid_load_kw.toFixed(2)} kW</span>
          </div>
          <div>
            <span className="text-slate-500 block text-[10px]">BASELINE LOAD</span>
            <span className="text-crimson font-bold">
              {activeInfo.baseline_grid_load_kw.toFixed(2)} kW
            </span>
          </div>
          <div>
            <span className="text-slate-500 block text-[10px]">PEAK SHAVED DELTA</span>
            <span className="text-cyan font-bold">
              {(activeInfo.baseline_grid_load_kw - activeInfo.grid_load_kw).toFixed(2)} kW
            </span>
          </div>
          <div>
            <span className="text-slate-500 block text-[10px]">STEP REWARD</span>
            <span className="text-amber font-bold">{activeInfo.mean_reward.toFixed(3)}</span>
          </div>
        </div>
      )}

      <svg
        ref={svgRef}
        width={dimensions.width}
        height={dimensions.height}
        className="w-full overflow-visible"
      />
    </div>
  );
}

/**
 * 2. MULTI-AGENT BATTERY STATE OF CHARGE (SoC %) TRAJECTORY CHART
 */
export function AgentSocChart({
  history,
}: {
  history: SimulationStepRecord[];
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const [dimensions, setDimensions] = useState({ width: 520, height: 270 });

  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setDimensions({
          width: Math.max(280, entry.contentRect.width),
          height: 270,
        });
      }
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!svgRef.current) return;
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const margin = { top: 18, right: 24, bottom: 32, left: 48 };
    const width = dimensions.width - margin.left - margin.right;
    const height = dimensions.height - margin.top - margin.bottom;

    const g = svg
      .append("g")
      .attr("transform", `translate(${margin.left},${margin.top})`);

    const x = d3.scaleLinear().domain([0, 23]).range([0, width]);
    const y = d3.scaleLinear().domain([0, 100]).range([height, 0]);

    // Physical SoC Reserve Limits (10% min, 95% ceiling)
    g.append("line")
      .attr("x1", 0)
      .attr("x2", width)
      .attr("y1", y(95))
      .attr("y2", y(95))
      .attr("stroke", "rgba(244, 63, 94, 0.3)")
      .attr("stroke-dasharray", "4,4");

    g.append("line")
      .attr("x1", 0)
      .attr("x2", width)
      .attr("y1", y(10))
      .attr("y2", y(10))
      .attr("stroke", "rgba(245, 158, 11, 0.3)")
      .attr("stroke-dasharray", "4,4");

    g.append("g")
      .attr("transform", `translate(0,${height})`)
      .call(
        d3
          .axisBottom(x)
          .ticks(8)
          .tickFormat((d) => `${Number(d)}h`)
      )
      .attr("color", "#64748B")
      .selectAll("text")
      .attr("font-family", "monospace");

    g.append("g")
      .call(
        d3
          .axisLeft(y)
          .ticks(5)
          .tickFormat((d) => `${d}%`)
      )
      .attr("color", "#64748B")
      .selectAll("text")
      .attr("font-family", "monospace");

    if (history.length === 0) return;

    const agentIds = Object.keys(history[0].agents);
    const palette = ["#818CF8", "#38BDF8", "#F59E0B", "#A855F7", "#EC4899", "#38BDF8"];

    agentIds.forEach((agentId, idx) => {
      const color = palette[idx % palette.length];
      const lineGen = d3
        .line<SimulationStepRecord>()
        .x((d) => x(d.step))
        .y((d) => y((d.agents[agentId]?.soc ?? 0.5) * 100))
        .curve(d3.curveMonotoneX);

      g.append("path")
        .datum(history)
        .attr("fill", "none")
        .attr("stroke", color)
        .attr("stroke-width", 2.2)
        .attr("d", lineGen);
    });
  }, [history, dimensions]);

  return (
    <div
      ref={containerRef}
      className="rounded-2xl border border-slate-800/90 bg-carbon/90 p-5 backdrop-blur-xl"
    >
      <div className="mb-2 flex items-center justify-between">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-cyan">
            BATTERY STORAGE HORIZON
          </span>
          <h3 className="font-display text-base font-bold text-white">
            Multi-Agent State of Charge (SoC %) Trajectories
          </h3>
        </div>
        <span className="font-mono text-[11px] text-slate-400">
          Bounds: [10% – 95%]
        </span>
      </div>
      <svg
        ref={svgRef}
        width={dimensions.width}
        height={dimensions.height}
        className="w-full overflow-visible"
      />
    </div>
  );
}

/**
 * 3. MARL TRAINING CONVERGENCE CURVES (MAPPO vs Independent PPO)
 */
export function TrainingCurvesChart({
  curves,
}: {
  curves: TrainingCurvesPayload | null;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const [dimensions, setDimensions] = useState({ width: 680, height: 320 });

  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setDimensions({
          width: Math.max(300, entry.contentRect.width),
          height: 320,
        });
      }
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!svgRef.current || !curves) return;
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const margin = { top: 20, right: 30, bottom: 38, left: 56 };
    const width = dimensions.width - margin.left - margin.right;
    const height = dimensions.height - margin.top - margin.bottom;

    const g = svg
      .append("g")
      .attr("transform", `translate(${margin.left},${margin.top})`);

    const mappoRaw = curves.mappo_reward_curve || [];
    const ippoRaw = curves.ippo_reward_curve || [];
    const maxEp = Math.max(mappoRaw.length, ippoRaw.length, 10);

    const allVals = [...mappoRaw, ...ippoRaw];
    const yMin = (d3.min(allVals) ?? -65) * 1.05;
    const yMax = Math.min(0, (d3.max(allVals) ?? -10) * 0.85);

    const x = d3.scaleLinear().domain([1, maxEp]).range([0, width]);
    const y = d3.scaleLinear().domain([yMin, yMax]).nice().range([height, 0]);

    g.append("g")
      .call(
        d3
          .axisLeft(y)
          .ticks(6)
          .tickSize(-width)
          .tickFormat(() => "")
      )
      .call((el) => el.select(".domain").remove())
      .call((el) =>
        el
          .selectAll("line")
          .attr("stroke", "rgba(148, 163, 184, 0.1)")
          .attr("stroke-dasharray", "3,3")
      );

    g.append("g")
      .attr("transform", `translate(0,${height})`)
      .call(d3.axisBottom(x).ticks(8).tickFormat((d) => `Ep ${d}`))
      .attr("color", "#64748B")
      .selectAll("text")
      .attr("font-family", "monospace");

    g.append("g")
      .call(d3.axisLeft(y).ticks(6))
      .attr("color", "#64748B")
      .selectAll("text")
      .attr("font-family", "monospace");

    // Helper for moving average smoothing
    const smoothSeries = (arr: number[], windowSize = 8) =>
      arr.map((_, idx) => {
        const start = Math.max(0, idx - windowSize + 1);
        const slice = arr.slice(start, idx + 1);
        return d3.mean(slice) ?? arr[idx];
      });

    // Plot IPPO Raw + Smoothed
    if (ippoRaw.length > 0) {
      const ippoSmooth = smoothSeries(ippoRaw, 8);
      const rawLine = d3
        .line<number>()
        .x((_, i) => x(i + 1))
        .y((d) => y(d));
      const smoothLine = d3
        .line<number>()
        .x((_, i) => x(i + 1))
        .y((d) => y(d))
        .curve(d3.curveMonotoneX);

      g.append("path")
        .datum(ippoRaw)
        .attr("fill", "none")
        .attr("stroke", "rgba(56, 189, 248, 0.18)")
        .attr("stroke-width", 1)
        .attr("d", rawLine);

      g.append("path")
        .datum(ippoSmooth)
        .attr("fill", "none")
        .attr("stroke", "#38BDF8")
        .attr("stroke-width", 2.2)
        .attr("d", smoothLine);
    }

    // Plot MAPPO Raw + Smoothed
    if (mappoRaw.length > 0) {
      const mappoSmooth = smoothSeries(mappoRaw, 8);
      const rawLine = d3
        .line<number>()
        .x((_, i) => x(i + 1))
        .y((d) => y(d));
      const smoothLine = d3
        .line<number>()
        .x((_, i) => x(i + 1))
        .y((d) => y(d))
        .curve(d3.curveMonotoneX);

      g.append("path")
        .datum(mappoRaw)
        .attr("fill", "none")
        .attr("stroke", "rgba(129, 140, 248, 0.2)")
        .attr("stroke-width", 1)
        .attr("d", rawLine);

      g.append("path")
        .datum(mappoSmooth)
        .attr("fill", "none")
        .attr("stroke", "#818CF8")
        .attr("stroke-width", 2.8)
        .attr("d", smoothLine);
    }
  }, [curves, dimensions]);

  return (
    <div
      ref={containerRef}
      className="rounded-2xl border border-slate-800/90 bg-carbon/90 p-5 backdrop-blur-xl"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-volt">
            STANDALONE TRAINING LOGS
          </span>
          <h3 className="font-display text-lg font-bold text-white">
            Episode Cooperative Reward Convergence: MAPPO (CTDE) vs. IPPO
          </h3>
        </div>
        <div className="flex items-center gap-4 font-mono text-xs">
          <span className="flex items-center gap-1.5 text-volt">
            <span className="h-2.5 w-2.5 rounded-full bg-volt" />
            MAPPO (Centralized Critic)
          </span>
          <span className="flex items-center gap-1.5 text-cyan">
            <span className="h-2.5 w-2.5 rounded-full bg-cyan" />
            Independent PPO (Local Critic)
          </span>
        </div>
      </div>
      <svg
        ref={svgRef}
        width={dimensions.width}
        height={dimensions.height}
        className="w-full overflow-visible"
      />
    </div>
  );
}

/**
 * 4. BENCHMARK BAR COMPARISON CHART (Peak Load, Cost, Variance across all 4 methods)
 */
export function BenchmarkBarChart({
  comparison,
}: {
  comparison: Record<string, MethodComparisonEntry> | null;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const [dimensions, setDimensions] = useState({ width: 640, height: 320 });

  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setDimensions({
          width: Math.max(300, entry.contentRect.width),
          height: 320,
        });
      }
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (!svgRef.current || !comparison) return;
    const svg = d3.select(svgRef.current);
    svg.selectAll("*").remove();

    const methods = Object.values(comparison);
    if (methods.length === 0) return;

    const margin = { top: 24, right: 24, bottom: 42, left: 50 };
    const width = dimensions.width - margin.left - margin.right;
    const height = dimensions.height - margin.top - margin.bottom;

    const g = svg
      .append("g")
      .attr("transform", `translate(${margin.left},${margin.top})`);

    const x0 = d3
      .scaleBand()
      .domain(methods.map((m) => m.policy_name))
      .rangeRound([0, width])
      .paddingInner(0.25);

    const metricsKeys = ["peak_load_kw", "total_cost_usd", "load_variance_kw2"] as const;
    const x1 = d3
      .scaleBand()
      .domain(metricsKeys)
      .rangeRound([0, x0.bandwidth()])
      .padding(0.1);

    const yMax =
      d3.max(methods, (m) =>
        Math.max(m.peak_load_kw, m.total_cost_usd, m.load_variance_kw2)
      ) ?? 100;
    const y = d3.scaleLinear().domain([0, yMax * 1.1]).nice().range([height, 0]);

    const colorMap: Record<string, string> = {
      peak_load_kw: "#818CF8",
      total_cost_usd: "#38BDF8",
      load_variance_kw2: "#F59E0B",
    };

    g.append("g")
      .attr("transform", `translate(0,${height})`)
      .call(
        d3.axisBottom(x0).tickFormat((d) => String(d).toUpperCase().replace(/_/g, " "))
      )
      .attr("color", "#94A3B8")
      .selectAll("text")
      .attr("font-family", "monospace")
      .attr("font-size", "11px");

    g.append("g")
      .call(d3.axisLeft(y).ticks(6))
      .attr("color", "#64748B")
      .selectAll("text")
      .attr("font-family", "monospace");

    const methodGroup = g
      .selectAll(".method-group")
      .data(methods)
      .enter()
      .append("g")
      .attr("transform", (d) => `translate(${x0(d.policy_name)},0)`);

    methodGroup
      .selectAll("rect")
      .data((d) =>
        metricsKeys.map((k) => ({
          key: k,
          value: Number(d[k]),
        }))
      )
      .enter()
      .append("rect")
      .attr("x", (d) => x1(d.key)!)
      .attr("y", (d) => y(d.value))
      .attr("width", x1.bandwidth())
      .attr("height", (d) => height - y(d.value))
      .attr("rx", 4)
      .attr("fill", (d) => colorMap[d.key]);
  }, [comparison, dimensions]);

  return (
    <div
      ref={containerRef}
      className="rounded-2xl border border-slate-800/90 bg-carbon/90 p-5 backdrop-blur-xl"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-amber">
            MULTI-METRIC EVALUATION BENCHMARK
          </span>
          <h3 className="font-display text-lg font-bold text-white">
            Peak Load, Cost & Load Variance (Lower is Better)
          </h3>
        </div>
        <div className="flex items-center gap-3 font-mono text-xs">
          <span className="flex items-center gap-1.5 text-volt">
            <span className="h-2.5 w-2.5 rounded-sm bg-volt" />
            Peak (kW)
          </span>
          <span className="flex items-center gap-1.5 text-cyan">
            <span className="h-2.5 w-2.5 rounded-sm bg-cyan" />
            Cost ($)
          </span>
          <span className="flex items-center gap-1.5 text-amber">
            <span className="h-2.5 w-2.5 rounded-sm bg-amber" />
            Variance (kW²)
          </span>
        </div>
      </div>
      <svg
        ref={svgRef}
        width={dimensions.width}
        height={dimensions.height}
        className="w-full overflow-visible"
      />
    </div>
  );
}
