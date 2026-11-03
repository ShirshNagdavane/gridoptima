
import type { Metadata } from "next";
import { Lexend, Syne, JetBrains_Mono } from "next/font/google";
// @ts-ignore — Next.js handles global CSS imports at build time.
import "./globals.css";

const lexend = Lexend({
  subsets: ["latin"],
  variable: "--font-lexend",
  weight: ["300", "400", "500", "600", "700"],
});

const syne = Syne({
  subsets: ["latin"],
  variable: "--font-syne",
  weight: ["600", "700", "800"],
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains",
  weight: ["400", "500", "600", "700"],
});

export const metadata: Metadata = {
  title: "GridOptima | Multi-Agent RL Smart Grid Telemetry",
  description:
    "Cooperative Multi-Agent Reinforcement Learning (MAPPO) for Distributed Energy Resource Scheduling & Grid Load Balancing.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`${lexend.variable} ${syne.variable} ${jetbrainsMono.variable} dark`}
    >
      <body className="min-h-screen bg-obsidian text-slate-100 antialiased selection:bg-volt/25 selection:text-volt">
        {children}
      </body>
    </html>
  );
}
