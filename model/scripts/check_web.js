// Stage 2.3 headless web checks (Playwright + Chromium, software WebGL).
//   node model/scripts/check_web.js gltf   -> model/review/2.3/gltf_check.json + three_*.png
//   node model/scripts/check_web.js demo   -> model/review/2.3/demo0_00/_25/_50/_75/_100.png (+ fps sample)
// Needs the `playwright` package resolvable (e.g. NODE_PATH=<dir>/node_modules); browsers from `npx playwright install chromium`.
// Serves the repository root on a local port with Node's http module (no external server).
const http = require("http"), fs = require("fs"), path = require("path");
const { chromium } = require("playwright");

const ROOT = path.resolve(__dirname, "..", "..");
const OUT = path.join(ROOT, "model", "review", "2.3");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
  ".glb": "model/gltf-binary", ".png": "image/png", ".css": "text/css", ".wasm": "application/wasm" };
const mode = process.argv[2] || "gltf";

const server = http.createServer((req, res) => {
  const p = path.join(ROOT, decodeURIComponent(req.url.split("?")[0]));
  if (!p.startsWith(ROOT) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "Content-Type": TYPES[path.extname(p)] || "application/octet-stream" });
  fs.createReadStream(p).pipe(res);
});

(async () => {
  await new Promise(r => server.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch({ headless: true, args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  const logs = [];
  page.on("console", m => logs.push(`[${m.type()}] ${m.text()}`));
  page.on("pageerror", e => logs.push(`[pageerror] ${e.message}`));
  try {
    if (mode === "gltf") {
      await page.goto(`${base}/model/review/2.3/gltf_check.html`);
      await page.waitForFunction(() => window.READY === true, null, { timeout: 180000 });
      const R = await page.evaluate(() => window.RESULTS);
      fs.writeFileSync(path.join(OUT, "gltf_check.json"), JSON.stringify(R, null, 1));
      for (const [f, r] of Object.entries(R.files)) {
        console.log("FILE", f, "load_ms", r.load_ms, "PASS", r.pass);
        for (const k of ["length_z", "height", "front_plus_z", "wheels_on_ground", "charge_port_car_left", "names", "extras", "wheel_spin"])
          console.log("  ", k, r[k].pass ? "pass" : "FAIL", JSON.stringify(k === "wheel_spin" ? {} : r[k]).slice(0, 200));
        for (const [n, l] of Object.entries(r.lids)) console.log("  ", n, l.pass ? "pass" : "FAIL", JSON.stringify(l));
      }
      for (const v of ["front34", "xray", "exploded", "lids_0", "lids_open"]) {
        await page.evaluate(v => window.setView(v), v);
        await page.screenshot({ path: path.join(OUT, `three_${v}.png`) });
        console.log("SHOT", `three_${v}.png`);
      }
    } else {
      await page.goto(`${base}/landing/demo0.html`);
      await page.waitForFunction(() => window.DEMO_READY === true, null, { timeout: 180000 });
      for (const pct of [0, 25, 50, 75, 100]) {
        await page.evaluate(p => { const m = document.documentElement.scrollHeight - innerHeight; window.scrollTo(0, m * p / 100); }, pct);
        await page.waitForTimeout(400);
        await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
        await page.screenshot({ path: path.join(OUT, `demo0_${String(pct).padStart(2, "0")}.png`) });
        console.log("SHOT", `demo0_${String(pct).padStart(2, "0")}.png`, await page.evaluate(() => JSON.stringify(window.DEMO_STATE)));
      }
      // determinism: same scroll -> same state, going back reverses
      const st = async p => page.evaluate(p => { const m = document.documentElement.scrollHeight - innerHeight; window.scrollTo(0, m * p); return new Promise(r =>
        requestAnimationFrame(() => requestAnimationFrame(() => r(JSON.stringify(window.DEMO_STATE))))); }, p);
      const a = await st(0.42), b = await st(0.9), c = await st(0.42);
      console.log("DETERMINISTIC", a === c ? "pass" : "FAIL", a, c);
      const fps = await page.evaluate(() => window.measureFps ? window.measureFps(2000) : null);
      console.log("FPS_SOFTWARE_GL", fps);
      await page.setViewportSize({ width: 900, height: 1100 }); await page.waitForTimeout(300);
      await page.screenshot({ path: path.join(OUT, "demo0_resize.png") });
      console.log("SHOT demo0_resize.png");
    }
  } finally {
    const bad = logs.filter(l => /error|warn/i.test(l));
    console.log("CONSOLE", bad.length ? bad.slice(0, 20).join("\n") : "no errors/warnings");
    await browser.close(); server.close();
  }
})().catch(e => { console.log("RUNNER_ERROR", e.message); process.exit(1); });
