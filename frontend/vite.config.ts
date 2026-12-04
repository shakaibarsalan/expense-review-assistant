import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs on :8080; Vite proxies to it so the session
// cookie stays first-party on localhost:5173.
const api = process.env.API_URL ?? "http://localhost:8080";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": api,
      "/auth": api,
      "/healthz": api,
    },
  },
  build: { outDir: "dist", sourcemap: false },
});
