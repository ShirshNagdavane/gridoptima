
"use client";

import React, { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Zap, ShieldCheck, Cpu, Activity, Database } from "lucide-react";

interface PreloaderProps {
  onComplete: () => void;
}

const BOOT_MODULES = [
  { label: "PETTINGZOO PARALLEL_ENV PHYSICS CORE", icon: Activity, threshold: 20 },
  { label: "CTDE MAPPO DECENTRALIZED ACTOR WEIGHTS", icon: Cpu, threshold: 50 },
  { label: "INFLUXDB TIME-SERIES TELEMETRY ENGINE", icon: Database, threshold: 78 },
  { label: "D3.JS HARMONIC GRID VISUALIZER READY", icon: ShieldCheck, threshold: 96 },
];

export default function Preloader({ onComplete }: PreloaderProps) {
  const [progress, setProgress] = useState(0);
  const [isExiting, setIsExiting] = useState(false);

  useEffect(() => {
    const interval = setInterval(() => {
      setProgress((prev) => {
        if (prev >= 100) {
          clearInterval(interval);
          return 100;
        }
        const increment = prev < 60 ? 4 : prev < 90 ? 3 : 2;
        return Math.min(100, prev + increment);
      });
    }, 32);

    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    if (progress === 100) {
      const timer = setTimeout(() => {
        setIsExiting(true);
        setTimeout(onComplete, 650);
      }, 350);
      return () => clearTimeout(timer);
    }
  }, [progress, onComplete]);

  return (
    <AnimatePresence>
      {!isExiting && (
        <motion.div
          key="gridoptima-preloader"
          initial={{ opacity: 1 }}
          exit={{
            opacity: 0,
            scale: 1.04,
            filter: "blur(12px)",
            transition: { duration: 0.6, ease: [0.22, 1, 0.36, 1] },
          }}
          className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#06070B] px-6 select-none overflow-hidden"
        >
          {/* Ambient energy core glow */}
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <motion.div
              animate={{
                scale: [1, 1.18, 1],
                opacity: [0.15, 0.28, 0.15],
              }}
              transition={{ duration: 3.5, repeat: Infinity, ease: "easeInOut" }}
              className="h-[440px] w-[440px] rounded-full bg-gradient-to-tr from-volt/25 via-cyan/15 to-transparent blur-3xl"
            />
          </div>

          {/* Animated SVG Rotating Smart-Grid Reactor Ring */}
          <div className="relative mb-8 flex h-32 w-32 items-center justify-center">
            <motion.svg
               className="absolute inset-0 h-full w-full"
              viewBox="0 0 120 120"
              animate={{ rotate: 360 }}
              transition={{ duration: 12, repeat: Infinity, ease: "linear" }}
            >
              <circle
                cx="60"
                cy="60"
                r="52"
                fill="none"
                stroke="rgba(129, 140, 248, 0.15)"
                strokeWidth="1.5"
                strokeDasharray="6 6"
              />
              <circle
                cx="60"
                cy="60"
                r="44"
                fill="none"
                stroke="url(#preloaderGrad)"
                strokeWidth="2.5"
                strokeDasharray="90 190"
                strokeLinecap="round"
              />
              <defs>
                <linearGradient id="preloaderGrad" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stopColor="#818CF8" />
                  <stop offset="100%" stopColor="#38BDF8" />
                </linearGradient>
              </defs>
            </motion.svg>

            <motion.svg
              className="absolute inset-0 h-full w-full"
              viewBox="0 0 120 120"
              animate={{ rotate: -360 }}
              transition={{ duration: 8, repeat: Infinity, ease: "linear" }}
            >
              <circle
                cx="60"
                cy="60"
                r="34"
                fill="none"
                stroke="rgba(56, 189, 248, 0.35)"
                strokeWidth="1.5"
                strokeDasharray="24 40"
              />
            </motion.svg>

            <motion.div
              initial={{ scale: 0.8, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              transition={{ duration: 0.5 }}
              className="relative flex h-14 w-14 items-center justify-center rounded-2xl border border-volt/40 bg-volt/10 shadow-volt-glow"
            >
              <Zap className="h-7 w-7 text-volt" />
            </motion.div>
          </div>

          {/* Brand Title */}
          <motion.div
            initial={{ y: 16, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            transition={{ duration: 0.5, delay: 0.1 }}
            className="text-center"
          >
            <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-volt/30 bg-volt/10 px-3.5 py-1 text-[11px] font-mono uppercase tracking-[0.25em] text-volt">
              <span className="h-1.5 w-1.5 rounded-full bg-volt animate-ping" />
              MARL DER CONTROL SYSTEM v1.0
            </div>
            <h1 className="font-display text-4xl sm:text-6xl font-extrabold tracking-tight text-white">
              GRID<span className="bg-gradient-to-r from-indigo-400 via-violet-300 to-sky-400 bg-clip-text text-transparent">OPTIMA</span>
            </h1>
            <p className="mt-2 text-xs sm:text-sm text-slate-400 font-light tracking-wide">
              Cooperative Multi-Agent Reinforcement Learning for Smart Grid Load Balancing
            </p>
          </motion.div>

          {/* Animated Harmonic Frequency Wave SVG */}
          <div className="my-6 w-full max-w-md overflow-hidden rounded-xl border border-slate-800/80 bg-slate-900/50 p-3 backdrop-blur-md">
            <div className="mb-1.5 flex items-center justify-between text-[11px] font-mono text-slate-400">
              <span>GRID FREQUENCY SYNCHRONIZATION</span>
              <span className="text-volt">50.00 Hz LOCKED</span>
            </div>
            <svg viewBox="0 0 400 42" className="h-9 w-full overflow-visible">
              <motion.path
                d="M 0 21 Q 25 2, 50 21 T 100 21 T 150 21 T 200 21 T 250 21 T 300 21 T 350 21 T 400 21"
                fill="none"
                stroke="#818CF8"
                strokeWidth="2"
                initial={{ pathLength: 0, opacity: 0.3 }}
                animate={{ pathLength: progress / 100, opacity: 1 }}
                transition={{ duration: 0.1 }}
              />
              <motion.path
                d="M 0 21 Q 25 40, 50 21 T 100 21 T 150 21 T 200 21 T 250 21 T 300 21 T 350 21 T 400 21"
                fill="none"
                stroke="#38BDF8"
                strokeWidth="1.2"
                strokeDasharray="4 4"
                initial={{ pathLength: 0, opacity: 0.2 }}
                animate={{ pathLength: progress / 100, opacity: 0.7 }}
                transition={{ duration: 0.1 }}
              />
            </svg>
          </div>

          {/* Progress Bar + Percentage */}
          <div className="w-full max-w-md">
            <div className="mb-2 flex items-baseline justify-between font-mono text-xs">
              <span className="text-slate-400">INITIALIZING NEURAL TELEMETRY</span>
              <span className="text-lg font-bold text-volt">{progress}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-900 p-0.5 border border-slate-800">
              <motion.div
                className="h-full rounded-full bg-gradient-to-r from-indigo-500 via-purple-500 to-sky-400 shadow-volt-glow"
                style={{ width: `${progress}%` }}
              />
            </div>

            {/* Subsystem Checklist */}
            <div className="mt-4 grid grid-cols-1 gap-1.5">
              {BOOT_MODULES.map((mod) => {
                const active = progress >= mod.threshold;
                const Icon = mod.icon;
                return (
                  <div
                    key={mod.label}
                    className={`flex items-center justify-between rounded-lg border px-3 py-1.5 font-mono text-[11px] transition-all duration-300 ${
                      active
                        ? "border-volt/30 bg-volt/5 text-slate-200"
                        : "border-slate-800/60 bg-slate-900/30 text-slate-600"
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <Icon className={`h-3.5 w-3.5 ${active ? "text-volt" : "text-slate-600"}`} />
                      <span>{mod.label}</span>
                    </div>
                    <span className={active ? "text-volt font-semibold" : "text-slate-600"}>
                      {active ? "ONLINE" : "WAIT"}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
