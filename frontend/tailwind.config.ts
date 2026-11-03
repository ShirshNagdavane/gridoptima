import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--font-lexend)", "sans-serif"],
        display: ["var(--font-syne)", "sans-serif"],
        mono: ["var(--font-jetbrains)", "monospace"],
      },
      colors: {
        obsidian: "#07080D",
        carbon: "#0E111A",
        panel: "#151926",
        volt: "#818CF8",     // Electric Indigo (Primary)
        cyan: "#38BDF8",     // Sky Blue (Secondary)
        amber: "#F59E0B",    // Solar Amber (Tariff/Warning)
        crimson: "#F43F5E",  // Rose Crimson (Baseline Spike)
      },
      boxShadow: {
        "volt-glow": "0 0 28px -4px rgba(129, 140, 248, 0.38)",
        "cyan-glow": "0 0 28px -4px rgba(56, 189, 248, 0.30)",
      },
    },
  },
  plugins: [],
};

export default config;
