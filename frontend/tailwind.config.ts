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
        obsidian: "#06070B",   // Deep Linear/Vercel midnight background
        carbon: "#0D1017",     // Elevated frosted slate card surface
        panel: "#141824",      // Interactive element surface
        volt: "#818CF8",       // Electric Indigo-Violet primary accent
        cyan: "#38BDF8",       // Sky-Cyan secondary telemetry accent
        amber: "#FBBF24",      // Warm Solar Gold accent
        crimson: "#FB7185",    // Soft Coral-Rose baseline spike
      },
      boxShadow: {
        "volt-glow": "0 0 30px -4px rgba(129, 140, 248, 0.32)",
        "cyan-glow": "0 0 30px -4px rgba(56, 189, 248, 0.28)",
      },
    },
  },
  plugins: [],
};

export default config;
