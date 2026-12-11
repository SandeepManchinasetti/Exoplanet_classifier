import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: {
          0: "#0b0c0e",
          1: "#101216",
          2: "#15181d",
          3: "#1b1f25",
        },
        rule: {
          DEFAULT: "#23262c",
          strong: "#343941",
        },
        paper: {
          DEFAULT: "#e8e4db",
          dim: "#a9a49a",
          faint: "#8a857c",
        },
        amber: {
          DEFAULT: "#dfa458",
          dim: "#a97b3f",
        },
        rust: "#cf6b57",
        steel: "#8fb3c4",
      },
      fontFamily: {
        serif: ["ui-serif", "Georgia", "Times New Roman", "serif"],
        mono: ["ui-monospace", "SF Mono", "Menlo", "Consolas", "monospace"],
        sans: ["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Helvetica Neue", "Arial", "sans-serif"],
      },
      letterSpacing: {
        label: "0.16em",
      },
    },
  },
  plugins: [],
};

export default config;
