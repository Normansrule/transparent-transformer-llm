// Copies the website (../docs) into web/, which is what the desktop app ships. Run before every build.
const fs = require("fs"), path = require("path");
const src = path.join(__dirname, "..", "..", "docs"), dst = path.join(__dirname, "..", "web");
fs.rmSync(dst, { recursive: true, force: true });
fs.cpSync(src, dst, { recursive: true });
console.log(`copied ${fs.readdirSync(dst).length} entries from docs/ into desktop/web/`);
