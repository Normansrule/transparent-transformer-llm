// The desktop app: one window showing the same studio as the website, loaded from files on this computer.
// The page runs sandboxed, with no access to Node.js or your files.
const { app, BrowserWindow, shell, Menu } = require("electron");
const path = require("path");

const isLocal = url => url.startsWith("file://");
const openOutside = url => { if (/^https?:/.test(url)) shell.openExternal(url); };

function createWindow() {
  const win = new BrowserWindow({
    width: 1360, height: 880, minWidth: 820, minHeight: 560,
    backgroundColor: "#0F2A47", title: "Transparent Transformer Studio",
    icon: path.join(__dirname, "build", "icon.png"), autoHideMenuBar: true,
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true },
  });
  // opens on the course map (the studio's "course" tool); every other tool is one click away in the sidebar
  win.loadFile(path.join(__dirname, "web", "app.html"), { hash: "/course" });
  // Links to GitHub and other websites open in your normal browser, not inside the app.
  win.webContents.setWindowOpenHandler(({ url }) => { openOutside(url); return { action: "deny" }; });
  win.webContents.on("will-navigate", (e, url) => { if (!isLocal(url)) { e.preventDefault(); openOutside(url); } });
  win.webContents.on("will-frame-navigate", e => { if (!isLocal(e.url)) { e.preventDefault(); openOutside(e.url); } });
  if (process.env.TT_SMOKE) smokeTest(win);
}

// TT_SMOKE=out-dir: open the app, visit several tools, save a screenshot of each, report, quit. Used to test builds.
async function smokeTest(win) {
  const fs = require("fs"), dir = process.env.TT_SMOKE, wait = ms => new Promise(r => setTimeout(r, ms));
  await new Promise(r => win.webContents.once("did-finish-load", r));
  const report = [];
  for (const route of ["home", "course", "train", "3d", "harness", "flashcards"]) {
    await win.webContents.executeJavaScript(`location.hash = "#/${route}"`);
    await wait(2500);
    const title = await win.webContents.executeJavaScript(
      `(document.querySelector("#frame").hidden ? document.querySelector("#home h1") : document.querySelector("#frame").contentDocument.querySelector("h1")).textContent`);
    fs.writeFileSync(require("path").join(dir, `desktop-${route}.png`), (await win.webContents.capturePage()).toPNG());
    report.push(`${route}: ${title}`);
  }
  console.log("SMOKE " + JSON.stringify(report));
  app.quit();
}

if (!app.requestSingleInstanceLock()) app.quit();
app.on("second-instance", () => { const w = BrowserWindow.getAllWindows()[0]; if (w) { if (w.isMinimized()) w.restore(); w.focus(); } });
app.whenReady().then(() => {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: "App", submenu: [{ role: "reload" }, { role: "togglefullscreen" }, { type: "separator" }, { role: "quit" }] },
    { label: "View", submenu: [{ role: "zoomIn" }, { role: "zoomOut" }, { role: "resetZoom" }, { role: "toggleDevTools" }] },
  ]));
  createWindow();
  app.on("activate", () => { if (BrowserWindow.getAllWindows().length === 0) createWindow(); });
});
app.on("window-all-closed", () => { if (process.platform !== "darwin") app.quit(); });
