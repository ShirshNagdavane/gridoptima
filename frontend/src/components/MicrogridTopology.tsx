
"use client";

import React from "react";
import { motion } from "framer-motion";
import { Zap, Sun, BatteryCharging, Car, Building2 } from "lucide-react";
import { AgentHardwareSpec, SimulationStepRecord } from "@/types/grid";

interface MicrogridTopologyProps {
  agentSpecs: AgentHardwareSpec[];
  currentStepData: SimulationStepRecord | null;
}

export default function MicrogridTopology({
  agentSpecs,
  currentStepData,
}: MicrogridTopologyProps) {
  const gridLoadKw = currentStepData?.grid_load_kw ?? 0;
  const baselineLoadKw = currentStepData?.baseline_grid_load_kw ?? 0;
  const targetLoadKw = currentStepData?.target_grid_load_kw ?? 8;
  const price = currentStepData?.price ?? 0.14;
  const hour = currentStepData?.hour ?? 12;

  const isPeakTariff = price >= 0.25;
  const isExportingTotal = gridLoadKw < 0;

  return (
    <div className="relative overflow-hidden rounded-2xl border border-slate-800/90 bg-carbon/90 p-5 backdrop-blur-xl">
      {/* Header bar */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-volt">
            LIVE POWER-FLOW SCHEMATIC
          </span>
          <h3 className="font-display text-lg font-bold text-white">
            Interactive Microgrid Bus & DER Node Topology
          </h3>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono">
          <span className="flex items-center gap-1.5 text-volt">
            <span className="h-2 w-2 rounded-full bg-volt" />
            Discharging / Supporting Grid
          </span>
          <span className="flex items-center gap-1.5 text-cyan">
            <span className="h-2 w-2 rounded-full bg-cyan" />
            Charging Battery
          </span>
          <span className="flex items-center gap-1.5 text-amber">
            <span className="h-2 w-2 rounded-full bg-amber" />
            Grid Draw
          </span>
        </div>
      </div>

      {/* Central Transformer Bus + DER Radial Feeders */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
        {/* Left: Substation Transformer Hub */}
        <div className="lg:col-span-4 flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-obsidian/90 p-4 relative">
          <div
            className={`mb-2 flex h-14 w-14 items-center justify-center rounded-2xl border transition-all duration-500 ${
              isExportingTotal
                ? "border-cyan/50 bg-cyan/10 text-cyan shadow-cyan-glow"
                : isPeakTariff
                ? "border-volt/50 bg-volt/10 text-volt shadow-volt-glow"
                : "border-slate-700 bg-slate-800/70 text-slate-200"
            }`}
          >
            <Zap className="h-7 w-7" />
          </div>
          <span className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
            SUBSTATION TRANSFORMER BUS
          </span>
          <div className="mt-1 font-mono text-2xl font-bold text-white">
            {gridLoadKw >= 0 ? `${gridLoadKw.toFixed(2)} kW` : `${gridLoadKw.toFixed(2)} kW (EXP)`}
          </div>
          <div className="mt-1 text-xs font-mono text-slate-400">
            Uncoord. Ref:{" "}
            <span className="text-crimson font-semibold">
              {baselineLoadKw.toFixed(2)} kW
            </span>
          </div>

          <div className="mt-3 w-full space-y-1.5 border-t border-slate-800/80 pt-3 text-xs font-mono">
            <div className="flex justify-between">
              <span className="text-slate-400">SIMULATION CLOCK:</span>
              <span className="text-white">{String(Math.floor(hour)).padStart(2, "0")}:00 HRS</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">TOU TARIFF RATE:</span>
              <span className={isPeakTariff ? "text-amber font-bold" : "text-volt"}>
                ${price.toFixed(2)}/kWh {isPeakTariff ? "(PEAK)" : ""}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">TARGET FLAT LOAD:</span>
              <span className="text-cyan">{targetLoadKw.toFixed(2)} kW</span>
            </div>
          </div>
        </div>

        {/* Right: Active DER Nodes with Animated Feeder Lines */}
        <div className="lg:col-span-8 grid grid-cols-1 sm:grid-cols-2 gap-3">
          {agentSpecs.map((spec) => {
            const telemetry = currentStepData?.agents?.[spec.agent_id];
            const soc = (telemetry?.soc ?? spec.initial_soc) * 100;
            const battKw = telemetry?.battery_kw ?? 0;
            const solarKw = telemetry?.solar_kw ?? 0;
            const netLoadKw = telemetry?.net_load_kw ?? 0;
            const flexDeltaKw = telemetry?.flex_delta_kw ?? 0;

            const isDischarging = battKw < -0.05;
            const isCharging = battKw > 0.05;

            const NodeIcon =
              spec.der_type === "ev_charger_home"
                ? Car
                : spec.der_type === "flexible_commercial"
                ? Building2
                : Sun;

            const borderColor = isDischarging
              ? "border-volt/45 bg-volt/[0.04]"
              : isCharging
              ? "border-cyan/45 bg-cyan/[0.04]"
              : "border-slate-800 bg-obsidian/75";

            return (
              <motion.div
                key={spec.agent_id}
                layout
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
                className={`relative rounded-xl border p-3.5 transition-colors duration-300 ${borderColor}`}
              >
                {/* Animated Power Flow Indicator Top Strip */}
                <div className="mb-2 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <div
                      className={`flex h-8 w-8 items-center justify-center rounded-lg border ${
                        isDischarging
                          ? "border-volt/40 bg-volt/15 text-volt"
                          : isCharging
                          ? "border-cyan/40 bg-cyan/15 text-cyan"
                          : "border-slate-700 bg-slate-800 text-slate-300"
                      }`}
                    >
                      <NodeIcon className="h-4 w-4" />
                    </div>
                    <div>
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono text-xs font-bold uppercase text-white">
                          {spec.agent_id}
                        </span>
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                          {spec.battery_capacity_kwh} kWh
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-400 capitalize">
                        {spec.der_type.replace(/_/g, " ")}
                      </p>
                    </div>
                  </div>

                  {/* Live Action Pill */}
                  <span
                    className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold ${
                      isDischarging
                        ? "bg-volt/15 text-volt border border-volt/30"
                        : isCharging
                        ? "bg-cyan/15 text-cyan border border-cyan/30"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {isDischarging
                      ? `DISCHARGE ${Math.abs(battKw).toFixed(1)}kW`
                      : isCharging
                      ? `CHARGE +${battKw.toFixed(1)}kW`
                      : "IDLE 0.0kW"}
                  </span>
                </div>

                {/* Animated SVG Feeder Line */}
                <div className="my-2">
                  <svg viewBox="0 0 240 12" className="h-3 w-full">
                    <line
                      x1="0"
                      y1="6"
                      x2="240"
                      y2="6"
                      stroke="#1E293B"
                      strokeWidth="2"
                    />
                    <motion.line
                      x1="0"
                      y1="6"
                      x2="240"
                      y2="6"
                      stroke={
                        isDischarging
                          ? "#818CF8"
                          : isCharging
                          ? "#38BDF8"
                          : "#F59E0B"
                      }
                      strokeWidth="2.5"
                      strokeDasharray="6 10"
                      animate={{
                        strokeDashoffset: isDischarging ? [0, 32] : [32, 0],
                      }}
                      transition={{
                        duration: 1.1,
                        repeat: Infinity,
                        ease: "linear",
                      }}
                    />
                  </svg>
                </div>

                {/* Battery SoC Progress Bar */}
                <div className="mb-2">
                  <div className="mb-1 flex justify-between font-mono text-[11px]">
                    <span className="flex items-center gap-1 text-slate-400">
                      <BatteryCharging className="h-3 w-3 text-volt" />
                      Battery SoC
                    </span>
                    <span className="font-bold text-white">{soc.toFixed(1)}%</span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-900 border border-slate-800">
                    <motion.div
                      className={`h-full rounded-full ${
                        soc > 60
                          ? "bg-gradient-to-r from-indigo-500 to-violet-400"
                          : soc > 25
                          ? "bg-gradient-to-r from-cyan to-blue-400"
                          : "bg-amber"
                      }`}
                      animate={{ width: `${Math.min(100, Math.max(5, soc))}%` }}
                      transition={{ duration: 0.25 }}
                    />
                  </div>
                </div>

                {/* Mini Telemetry Footer */}
                <div className="grid grid-cols-3 gap-1 pt-1 border-t border-slate-800/80 font-mono text-[10px]">
                  <div>
                    <span className="text-slate-500 block">SOLAR PV</span>
                    <span className="text-cyan font-semibold">{solarKw.toFixed(2)} kW</span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">FLEX SHIFT</span>
                    <span className="text-amber font-semibold">
                      {flexDeltaKw >= 0 ? `+${flexDeltaKw.toFixed(2)}` : flexDeltaKw.toFixed(2)} kW
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="text-slate-500 block">NET GRID</span>
                    <span
                      className={
                        netLoadKw < 0 ? "text-volt font-semibold" : "text-slate-200 font-semibold"
                      }
                    >
                      {netLoadKw.toFixed(2)} kW
                    </span>
                  </div>
                </div>
              </motion.div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
