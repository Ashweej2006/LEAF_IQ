import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Palette extracted directly from PrismaHero (#E1E0CC warm bone + #000000 void black)
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        primary: {
          DEFAULT: "#E1E0CC",
          foreground: "#090908",
        },
        bone: {
          DEFAULT: "#E1E0CC",
          soft: "rgba(225, 224, 204, 0.72)",
          muted: "rgba(225, 224, 204, 0.46)",
        },
        obsidian: {
          DEFAULT: "#080807",
          surface: "#10100E",
          card: "#141411",
          elevated: "#1A1A16",
          border: "#262620",
          "border-strong": "#35342C",
        },
        status: {
          healthy: "#84AD82",
          disease: "#D96B52",
          uncertain: "#D9A441",
        },
      },
      fontFamily: {
        sans: [
          '"Segoe UI"',
          "system-ui",
          "-apple-system",
          "BlinkMacSystemFont",
          "sans-serif",
        ],
      },
      keyframes: {
        "aurora-drift": {
          "0%, 100%": { transform: "translate3d(0, 0, 0) scale(1)" },
          "50%": { transform: "translate3d(2%, -3%, 0) scale(1.06)" },
        },
      },
      animation: {
        "aurora-drift": "aurora-drift 14s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};

export default config;
