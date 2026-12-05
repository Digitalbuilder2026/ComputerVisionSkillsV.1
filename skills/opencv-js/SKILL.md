---
name: opencv-js
description: Build browser (and Node.js) computer-vision apps with OpenCV.js 5.x — loading opencv.js, reading images/canvas/webcam into cv.Mat, image processing (blur, edges, threshold, contours, morphology, color masks, warps), feature matching, QR/ArUco, face detection with FaceDetectorYN, ONNX inference with cv.readNetFromONNX, and correct memory management (mat.delete()). Use whenever the user wants OpenCV in a web page, HTML/JS app, React/Vite app, webcam filter, or "OpenCV.js". Not for Python cv2 (use the opencv skill) or neural-network-first browser apps where TensorFlow.js is the better fit (use the tensorflow-js skill).
---

# OpenCV.js — 5.x

Grounded in the official OpenCV.js tutorials at https://docs.opencv.org/5.x/js_tutorials/js_tutorials.html
and the binding whitelist `platforms/js/opencv_js.config.py` on the `5.x` branch (scraped 2026-12-05).
OpenCV.js is OpenCV's C++ compiled to WebAssembly with Emscripten. It runs inside a web page
or Node.js — not in Claude's shell — so Claude's job is to **write** the page/app and, where
possible, test it with a headless browser (Playwright).

## Getting opencv.js

| Source | URL / command | Notes |
|---|---|---|
| Official prebuilt (5.x) | `https://docs.opencv.org/5.x/opencv.js` (or pinned `https://docs.opencv.org/5.0/opencv.js`) | ~10 MB, wasm embedded. Self-host a copy for production |
| Official prebuilt (4.x) | `https://docs.opencv.org/4.x/opencv.js` | Use only if you need Haar `CascadeClassifier`/HOG in the browser |
| Release zip | `opencv-<ver>-docs.zip` on https://github.com/opencv/opencv/releases | contains `opencv.js` |
| npm (community) | `npm i @techstark/opencv-js` (5.0.0-release.1, re-packages the official 5.0 file, TS types) | for bundlers (Vite/webpack/React) |
| Build yourself | https://docs.opencv.org/5.x/js_tutorials/js_setup/js_setup/js_setup.html | custom module set, SIMD/threads |

## Loading — the 5.x way (`cv` may be a Promise)

In 5.x the global `cv` is **promise-typed** and must be awaited (official tutorial). Use this
loader everywhere; it also works with 4.x builds:

```html
<p id="status">Loading OpenCV.js…</p>
<script>
  // Resolve the cv module whether it is a Promise (5.x) or an Emscripten Module object (4.x).
  async function getCV() {
    if (typeof cv === "undefined") throw new Error("opencv.js not loaded");
    if (cv instanceof Promise) { cv = await cv; }
    else if (!cv.Mat) { await new Promise(r => { cv.onRuntimeInitialized = r; }); }
    return cv;
  }
  async function onOpenCvReady() {
    await getCV();
    document.getElementById("status").textContent = "OpenCV.js ready";
    main();
  }
</script>
<script async src="opencv.js" onload="onOpenCvReady()"></script>
```

Bundler (Vite/React) with the npm package:
```js
import cvModule from "@techstark/opencv-js";
export async function getCV() {
  if (cvModule instanceof Promise) return await cvModule;
  if (cvModule.Mat) return cvModule;
  await new Promise(r => { cvModule.onRuntimeInitialized = r; });
  return cvModule;
}
```
Serve pages over `http://localhost` (e.g. `python -m http.server`), not `file://` — webcams and
`fetch()` of model files need a secure context or same origin.

## Rule #1: memory. Every `cv.Mat`/`cv.MatVector`/object you create must be `.delete()`d

OpenCV.js objects live on the Emscripten heap; the JS garbage collector does **not** free them.
Leaking a Mat per video frame crashes the tab within seconds. Pattern:

```js
let src = cv.imread("canvasInput"), gray = new cv.Mat();
try {
  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  cv.imshow("canvasOutput", gray);
} finally {
  src.delete(); gray.delete();
}
```
Also delete: Mats returned by `MatVector.get(i)`, `cv.Mat.ones/zeros/eye` kernels, detectors,
`cv.MatVector`, `cv.KeyPointVector`, `cv.DMatchVector`, nets, `CLAHE`, background subtractors.
For video loops, **allocate Mats once outside the loop** and reuse them; delete on stop.

## Conventions that differ from Python cv2

- Output arguments are passed in: `cv.GaussianBlur(src, dst, new cv.Size(5,5), 0)` — no return values.
- `cv.imread(imgOrCanvasOrId)` returns **RGBA** `CV_8UC4` (canvas order), not BGR. Use `COLOR_RGBA2GRAY`, `COLOR_RGBA2RGB`, `COLOR_RGBA2BGR` (FaceDetectorYN and most DNN code expect 3-channel).
- `cv.imshow(canvasOrId, mat)` draws 1, 3 or 4 channel 8-bit Mats to a canvas.
- Structs: `new cv.Size(w,h)`, `new cv.Point(x,y)`, `new cv.Rect(x,y,w,h)`, `new cv.Scalar(r,g,b,a)` (or plain `[r,g,b,a]` arrays / `{x,y}` objects in drawing calls).
- Pixel data: `mat.data` (Uint8Array), `data32F`, `data32S`, ... ; `mat.ucharPtr(row, col)`; `mat.roi(rect)` (a view, delete it too).
- Constructors: `new cv.Mat(rows, cols, cv.CV_8UC4)`, `cv.Mat.zeros(r,c,type)`, `cv.matFromArray(r,c,type,array)`, `cv.matFromImageData(imageData)`.
- Contours come back in a `cv.MatVector`; hierarchy in a `cv.Mat`.
- Classes are created with `new` or `.create(...)` per the binding (e.g. `new cv.ORB()`, `new cv.BFMatcher(cv.NORM_HAMMING, true)`, `new cv.FaceDetectorYN(...)`).

## What is (and isn't) in the official 5.x build

Exported (from `opencv_js.config.py`, 5.x branch): core arithmetic/`inRange`/`split`/`merge`/`normalize`/`kmeans`/`LUT`;
almost all of imgproc (`cvtColor`, `resize`, blur/filters, `Canny`, `threshold`, `adaptiveThreshold`,
morphology, `findContours`, contour measures, `HoughLines(P)`, `HoughCircles`, `warpAffine`,
`warpPerspective`, `getPerspectiveTransform`, `matchTemplate`, `calcHist`, `equalizeHist`, `createCLAHE`,
`grabCut`, `watershed`, `distanceTransform`, `connectedComponentsWithStats`, drawing + `putText`, `IntelligentScissorsMB`);
objdetect `QRCodeDetector`, `QRCodeDetectorAruco`, `barcode_BarcodeDetector`, aruco `ArucoDetector`/`CharucoDetector`,
`FaceDetectorYN`; video `calcOpticalFlowPyrLK`, `calcOpticalFlowFarneback`, `meanShift`, `CamShift`,
`BackgroundSubtractorMOG2`, `TrackerMIL`; dnn `readNet`, `readNetFromONNX`, `readNetFromTFLite`, `blobFromImage`,
`Net.setInput/forward/getUnconnectedOutLayersNames`; features `ORB`, `MSER`, `FastFeatureDetector`, `GFTTDetector`,
`SimpleBlobDetector`, `BFMatcher`, `drawKeypoints`, `drawMatches`; photo `inpaint`, HDR/tonemap;
3d `findHomography`, `solvePnP(Ransac)`, `Rodrigues`, `projectPoints`, `undistort`, `estimateAffine2D`.

**Not** in the 5.x build: `CascadeClassifier`, `HOGDescriptor` (moved to contrib in 5.0), `SIFT`, `AKAZE`,
KCF/CSRT trackers, `readNetFromCaffe/Darknet/Tensorflow`, `imread` from file paths/URLs (browser decoding only),
`VideoWriter` (use `MediaRecorder` on a canvas stream). If you need Haar cascades in the browser, load
the 4.x build and the XML via the FS helper below — and tell the user it is the legacy approach.

## Canonical snippets

### Image from `<input type=file>` → process → canvas
```js
imgEl.onload = async () => {
  const cv = await getCV();
  const src = cv.imread(imgEl), gray = new cv.Mat(), edges = new cv.Mat();
  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
  cv.Canny(gray, edges, 50, 150);
  cv.imshow("canvasOutput", edges);
  src.delete(); gray.delete(); edges.delete();
};
fileInput.onchange = e => { imgEl.src = URL.createObjectURL(e.target.files[0]); };
```

### Webcam loop (official pattern, allocation outside the loop)
```js
const video = document.getElementById("videoInput");          // <video width=640 height=480 playsinline>
const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
video.srcObject = stream; await video.play();
const w = video.width, h = video.height;                        // cv.VideoCapture uses the element's width/height attrs
const cap = new cv.VideoCapture(video);
const src = new cv.Mat(h, w, cv.CV_8UC4), dst = new cv.Mat(h, w, cv.CV_8UC1);
let running = true;
function frame() {
  if (!running) { src.delete(); dst.delete(); stream.getTracks().forEach(t => t.stop()); return; }
  cap.read(src);                                                 // src must be CV_8UC4, same size as video
  cv.cvtColor(src, dst, cv.COLOR_RGBA2GRAY);
  cv.imshow("canvasOutput", dst);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
```
Set `video.width`/`video.height` attributes (not just CSS) before creating `cv.VideoCapture`.

### Contours: count and box objects
```js
const src = cv.imread("canvasInput"), gray = new cv.Mat(), bin = new cv.Mat();
cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
cv.threshold(gray, bin, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
const contours = new cv.MatVector(), hierarchy = new cv.Mat();
cv.findContours(bin, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
let count = 0;
for (let i = 0; i < contours.size(); i++) {
  const c = contours.get(i);
  if (cv.contourArea(c) > 100) {
    const r = cv.boundingRect(c); count++;
    cv.rectangle(src, new cv.Point(r.x, r.y), new cv.Point(r.x + r.width, r.y + r.height), [0, 255, 0, 255], 2);
  }
  c.delete();
}
cv.imshow("canvasOutput", src);
[src, gray, bin, contours, hierarchy].forEach(m => m.delete());
```

### Loading model/XML files into the Emscripten file system
```js
async function fetchToFS(cv, url, path) {
  const buf = new Uint8Array(await (await fetch(url)).arrayBuffer());
  try { cv.FS_unlink(path); } catch (_) {}
  cv.FS_createDataFile("/", path, buf, true, false, false);    // name relative to "/"
  return "/" + path;
}
```
(Node.js: mount the real disk with `FS.mount(FS.filesystems.NODEFS, {root: dir}, "/work")` in `Module.preRun`, per the official Node tutorial.)

### Face detection with YuNet (works in 5.x)
```js
const modelPath = await fetchToFS(cv, "face_detection_yunet_2023mar.onnx", "yunet.onnx");
const det = new cv.FaceDetectorYN(modelPath, "", new cv.Size(320, 320), 0.9, 0.3, 5000);
const src = cv.imread(imgEl), bgr = new cv.Mat(), faces = new cv.Mat();
cv.cvtColor(src, bgr, cv.COLOR_RGBA2BGR);
det.setInputSize(new cv.Size(src.cols, src.rows));
det.detect(bgr, faces);                          // faces: N x 15 CV_32F
for (let i = 0; i < faces.rows; i++) {
  const f = faces.data32F.subarray(i * 15, i * 15 + 15);  // x,y,w,h, 5 landmarks, score
  cv.rectangle(src, {x: f[0], y: f[1]}, {x: f[0] + f[2], y: f[1] + f[3]}, [0, 255, 0, 255], 2);
}
cv.imshow("canvasOutput", src);
src.delete(); bgr.delete(); faces.delete();     // keep det for reuse; det.delete() on teardown
```
Model: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet (host the .onnx yourself).

### ONNX classification / detection with `cv.dnn`
```js
const net = cv.readNetFromONNX(await fetchToFS(cv, "model.onnx", "model.onnx"));
const src = cv.imread(imgEl), rgb = new cv.Mat();
cv.cvtColor(src, rgb, cv.COLOR_RGBA2RGB);
const blob = cv.blobFromImage(rgb, 1 / 255, new cv.Size(224, 224), new cv.Scalar(0, 0, 0), false, false);
net.setInput(blob);
const out = net.forward();                      // out.data32F holds the scores
const scores = Array.from(out.data32F);
[src, rgb, blob, out].forEach(m => m.delete());
```
OpenCV.js DNN is single-threaded wasm on CPU: fine for small models (MobileNet, YuNet, YOLO-nano at
320 px). For heavier models or GPU, use TensorFlow.js or ONNX Runtime Web instead.

## Workflow rules for Claude
1. Default to the 5.x build and the `getCV()` loader. Self-host `opencv.js` in the project for anything beyond a demo.
2. Before using a function, check it is in the 5.x export list above; otherwise implement it from primitives or say it's unavailable.
3. Every new `cv.*` object gets a matching `.delete()` (use `try/finally`). In loops, preallocate.
4. Convert RGBA → the channel order the algorithm needs.
5. Ship a runnable single `index.html` (or Vite app) plus instructions: `python -m http.server 8000`.
6. Test with Playwright headless Chromium when available (load page, wait for the ready status,
   feed a test image, screenshot the output canvas, assert no console errors). Webcam tests need
   `--use-fake-device-for-media-stream --use-fake-ui-for-media-stream`.

## References in this skill
- `references/api-cheatsheet.md` — Mat API, types, struct helpers, full binding whitelist by module.
- `references/sources.md` — URLs scraped.
- `assets/starter.html` — complete, working single-file template (image + webcam + edge/contour demo).
