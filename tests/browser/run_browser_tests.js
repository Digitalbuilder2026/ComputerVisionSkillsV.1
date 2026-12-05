// Headless-Chromium tests for the browser skills (opencv-js, tensorflow-js).
// Setup (once, in tests/browser/):
//   npm i @tensorflow/tfjs@4.22.0 @tensorflow/tfjs-backend-wasm@4.22.0 @tensorflow-models/coco-ssd@2.2.3 \
//         @techstark/opencv-js@5.0.0-release.1 playwright
// Run:
//   node run_browser_tests.js                    # opencv-js starter + tfjs API + tfjs starter (needs storage.googleapis.com)
//   YOLO_WEB_MODEL=/path/yolo26n_web_model node run_browser_tests.js   # also tests assets/yolo-tfjs.js
// Optional: BUS_JPG=/path/bus.jpg (defaults to a synthetic image; YOLO/COCO assertions need a real photo).
// CDN script URLs in the starters are routed to the local npm files, so the pages are tested unmodified.
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..", "..");
const NM = path.join(__dirname, "node_modules");
const BUS = process.env.BUS_JPG;
let failed = 0;
const check = (name, ok, info = "") => { console.log(`${ok ? "PASS" : "FAIL"} ${name} ${info}`); if (!ok) failed++; };

function routeCdn(page) {
  return page.route("https://cdn.jsdelivr.net/npm/**", r => {
    const u = new URL(r.request().url()).pathname.replace(/^\/npm\//, "").replace(/^((?:@[^/]+\/)?[^/@]+)@[^/]+/, "$1");   // drop "@version"
    r.fulfill({ path: path.join(NM, u) });
  });
}

async function opencvJs(browser) {
  const dir = path.join(ROOT, "skills", "opencv-js", "assets");
  const p = await browser.newPage(); const errs = [];
  p.on("pageerror", e => errs.push(e.message));
  await p.route("http://t.local/**", r => {
    const u = new URL(r.request().url()).pathname;
    if (u === "/opencv.js") return r.fulfill({ path: path.join(NM, "@techstark/opencv-js/dist/opencv.js") });
    r.fulfill({ path: path.join(dir, u) });
  });
  await p.goto("http://t.local/starter.html");
  await p.waitForFunction(() => /ready|Fail/.test(document.getElementById("status").textContent), null, { timeout: 90000 });
  check("opencv-js loads", (await p.textContent("#status")).includes("ready"));
  // synthetic test image: 4 dark shapes on white
  const png = await p.evaluate(() => { const c = document.createElement("canvas"); c.width = 320; c.height = 240;
    const x = c.getContext("2d"); x.fillStyle = "#fff"; x.fillRect(0, 0, 320, 240); x.fillStyle = "#000";
    x.fillRect(20, 20, 60, 40); x.beginPath(); x.arc(200, 60, 30, 0, 7); x.fill(); x.fillRect(40, 150, 50, 50);
    x.beginPath(); x.arc(240, 180, 25, 0, 7); x.fill(); return c.toDataURL().split(",")[1]; });
  const tmp = path.join(require("os").tmpdir(), "ocvjs_test.png"); fs.writeFileSync(tmp, Buffer.from(png, "base64"));
  await p.selectOption("#mode", "contours");
  await p.setInputFiles("#fileInput", tmp);
  await p.waitForFunction(() => document.getElementById("info").textContent.length > 0, null, { timeout: 20000 });
  const info = await p.textContent("#info");
  check("opencv-js contours", info === "objects: 4", info);
  check("opencv-js no page errors", errs.length === 0, errs.join("; "));
  await p.close();
}

async function tfjsApi(browser) {
  const p = await browser.newPage();
  await p.route("http://t.local/**", r => {
    const u = new URL(r.request().url()).pathname;
    if (u === "/") return r.fulfill({ contentType: "text/html", body:
      '<script src="/nm/@tensorflow/tfjs/dist/tf.min.js"></script><script src="/nm/@tensorflow/tfjs-backend-wasm/dist/tf-backend-wasm.min.js"></script><canvas id="c" width="64" height="48"></canvas><canvas id="o"></canvas>' });
    r.fulfill({ path: path.join(NM, u.slice(4)) });
  });
  await p.goto("http://t.local/");
  const r = await p.evaluate(async () => {
    await tf.ready(); const c = document.getElementById("c");
    const n0 = tf.memory().numTensors;
    const x = tf.tidy(() => tf.browser.fromPixels(c).resizeBilinear([224, 224]).toFloat().div(255).expandDims(0));
    const shape = x.shape.join(); x.dispose();
    const bx = tf.tensor2d([[0, 0, 10, 10], [0, 0, 10.5, 10], [20, 20, 30, 30]]), sc = tf.tensor1d([0.9, 0.8, 0.7]);
    const k = await tf.image.nonMaxSuppressionAsync(bx, sc, 10, 0.5, 0.25); const keep = Array.from(await k.data()); tf.dispose([bx, sc, k]);
    const m = tf.sequential({ layers: [tf.layers.dense({ inputShape: [4], units: 2 })] });
    await m.save("indexeddb://t"); const m2 = await tf.loadLayersModel("indexeddb://t");
    const same = (await m.predict(tf.ones([1, 4])).data())[0] === (await m2.predict(tf.ones([1, 4])).data())[0];
    tf.wasm.setWasmPaths("/nm/@tensorflow/tfjs-backend-wasm/dist/"); await tf.setBackend("wasm"); await tf.ready();
    const wasm = tf.getBackend(); await tf.setBackend("webgl");
    return { shape, leak: tf.memory().numTensors - n0, keep, same, wasm };
  });
  check("tfjs preprocess shape", r.shape === "1,224,224,3", r.shape);
  check("tfjs nonMaxSuppressionAsync", JSON.stringify(r.keep) === "[0,2]", JSON.stringify(r.keep));
  check("tfjs indexeddb save/load", r.same);
  check("tfjs wasm backend", r.wasm === "wasm");
  await p.close();
}

async function tfjsStarter(browser) {
  const dir = path.join(ROOT, "skills", "tensorflow-js", "assets");
  const p = await browser.newPage(); const errs = [];
  p.on("pageerror", e => errs.push(e.message));
  await routeCdn(p);
  await p.route("http://t.local/**", r => r.fulfill({ path: path.join(dir, new URL(r.request().url()).pathname) }));
  await p.goto("http://t.local/starter.html");
  await p.waitForFunction(() => window.modelReady || /Failed/.test(document.getElementById("status").textContent), null, { timeout: 120000 });
  const status = await p.textContent("#status");
  check("tfjs starter model loads (needs storage.googleapis.com)", status.includes("ready"), status);
  if (BUS && status.includes("ready")) {
    await p.setInputFiles("#fileInput", BUS);
    await p.waitForFunction(() => window.lastCounts, null, { timeout: 60000 });
    const counts = await p.evaluate(() => window.lastCounts);
    check("tfjs starter detects person+bus", counts.person >= 1 && counts.bus === 1, JSON.stringify(counts));
  }
  check("tfjs starter no page errors", errs.length === 0, errs.join("; "));
  await p.close();
}

async function tfjsYolo(browser) {
  const mdir = process.env.YOLO_WEB_MODEL; if (!mdir || !BUS) return console.log("SKIP yolo-tfjs (set YOLO_WEB_MODEL and BUS_JPG)");
  const p = await browser.newPage();
  await p.route("http://t.local/**", r => {
    const u = new URL(r.request().url()).pathname;
    if (u === "/") return r.fulfill({ contentType: "text/html", body:
      '<script src="/nm/@tensorflow/tfjs/dist/tf.min.js"></script><script src="/yolo-tfjs.js"></script><img id="i" src="/img.jpg">' });
    if (u === "/yolo-tfjs.js") return r.fulfill({ path: path.join(ROOT, "skills", "tensorflow-js", "assets", "yolo-tfjs.js") });
    if (u === "/img.jpg") return r.fulfill({ path: BUS });
    r.fulfill({ path: u.startsWith("/nm/") ? path.join(NM, u.slice(4)) : path.join(mdir, u.replace("/m/", "")) });
  });
  await p.goto("http://t.local/");
  await p.waitForFunction(() => document.getElementById("i").complete);
  const r = await p.evaluate(async () => {
    const m = await tf.loadGraphModel("/m/model.json"); const img = document.getElementById("i");
    await detectYOLO(m, img); const n0 = tf.memory().numTensors; const d = await detectYOLO(m, img);
    return { leak: tf.memory().numTensors - n0, labels: d.map(x => x.label) };
  });
  check("yolo-tfjs detections", r.labels.filter(l => l === "person").length >= 3 && r.labels.includes("bus"), r.labels.join(","));
  check("yolo-tfjs no tensor leak", r.leak === 0, `leak=${r.leak}`);
  await p.close();
}

(async () => {
  const browser = await chromium.launch();
  for (const t of [opencvJs, tfjsApi, tfjsStarter, tfjsYolo]) {
    try { await t(browser); } catch (e) { check(t.name, false, e.message); }
  }
  await browser.close();
  console.log(failed ? `${failed} failed` : "all passed");
  process.exit(failed ? 1 : 0);
})();
