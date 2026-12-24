# 🖥️ Transparent Transformer Studio: the desktop app

The same studio as the [website](https://YOUR_GITHUB_USERNAME.github.io/transparent-transformer-llm/app.html), in a window of its own, with every file on your computer.

## Download

Installers are on the **[Releases page](https://github.com/YOUR_GITHUB_USERNAME/transparent-transformer-llm/releases)**, built automatically on real Windows, macOS and Linux machines by [`.github/workflows/desktop.yml`](../.github/workflows/desktop.yml).

| your computer | file |
|---|---|
| Windows | `Transparent-Transformer-Studio-Setup-*.exe` (installer) or `...-Portable-*.exe` (runs without installing) |
| macOS | the `.dmg` for Apple Silicon (`arm64`) or Intel (`x64`) |
| Linux | `.AppImage` (`chmod +x`, then run) or `.deb` |

The builds are **not code-signed**, because signing certificates cost money. Windows may say "Windows protected your PC": click **More info → Run anyway**. On macOS, right-click the app and choose **Open** the first time.

## Make a release

```bash
git tag v1.0.0 && git push origin v1.0.0      # about 10 minutes later the installers appear on the Releases page
```

## Build it yourself

Needs [Node.js](https://nodejs.org) 20 or newer.

```bash
cd desktop
npm install          # downloads Electron, about 100 MB
npm start            # run it
npm run dist         # build an installer for this computer into desktop/dist/
```

## How it works

[`main.js`](main.js) opens one window and loads `web/app.html`, a copy of the website made by [`scripts/sync.js`](scripts/sync.js). The page runs sandboxed, with no access to Node.js or your files; links to other websites open in your normal browser. Running with `TT_SMOKE=some/folder` opens four tools, saves a screenshot of each and quits, which is how every build is tested.
