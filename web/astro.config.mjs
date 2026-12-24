// The course shell. `npm run build` writes static pages to docs/learn/ (one .html file per page, styles inlined,
// plain scripts from public/js), so the course opens from file:// in the desktop app and works offline.
import { defineConfig } from "astro/config";

export default defineConfig({
  outDir: "../docs/learn",
  build: { format: "file", inlineStylesheets: "always" },
  devToolbar: { enabled: false },
  vite: { build: { emptyOutDir: true } },
});
