import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Builds the CompareCanvas layout harness; web/test/compare_layout.test.mjs drives it in headless Chrome.
export default defineConfig({
  root: import.meta.dirname,
  base: "./",
  logLevel: "warn",
  plugins: [react(), tailwindcss()],
  build: { emptyOutDir: true },
});
