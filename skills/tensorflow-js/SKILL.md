---
name: tensorflow-js
description: Build in-browser (and Node.js) computer-vision apps with TensorFlow.js 4.22 — object detection (COCO-SSD, or your own YOLO converted to TF.js), image classification (MobileNet), face detection, body pose (MoveNet/BlazePose), hand landmarks, segmentation and depth, webcam loops drawn on a canvas, transfer learning in the page, and converting Keras/TensorFlow/Ultralytics models to TF.js format. Use whenever the user wants ML/vision that runs client-side in a web page or Node with `@tensorflow/tfjs`, `@tensorflow-models/*`, `tf.loadGraphModel`, `tensorflowjs_converter`, or asks to "run the model in the browser".
---

# TensorFlow.js — `@tensorflow/tfjs` 4.22.0

Grounded in the official docs (tensorflow.org/js guides, js.tensorflow.org/api, the
`tensorflow/tfjs` and `tensorflow/tfjs-models` READMEs) scraped 2026-12-05, and verified in
headless Chromium: COCO-SSD starter, a converted Keras 3 model, and a converted YOLO26n
model with the decoder in `assets/yolo-tfjs.js`. See `references/sources.md`.

**Status to know:** 4.22.0 (Oct 2024) is still the latest release; the `@tensorflow-models/*`
packages were last published 2023–2024. The library is stable and works, but it isn't being
released actively. For face/hand/pose landmarks with current models, Google's actively
released alternative is MediaPipe Tasks Vision (`@mediapipe/tasks-vision`, a separate API that
isn't covered here). License: Apache-2.0.

**Where it runs:** the user's browser (GPU through WebGL/WebGPU, or WASM/CPU) or Node.js.
Claude writes the page; the user opens it. In Claude's cloud shell you can test pages in the
pre-installed headless Chromium (WebGL works via software rendering, so it's slow but correct).
A webcam needs the user's machine, served over `http://localhost` or https.

## Load the library

Script tags (no build step). **Pin versions**:
```html
<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js"></script>
<!-- globals: tf, cocoSsd (mobilenet, poseDetection, faceDetection, handPoseDetection, ...) -->
```
npm / bundler (Vite, webpack):
```bash
npm i @tensorflow/tfjs@4.22.0            # union bundle: core + layers + converter + webgl + cpu backends
npm i @tensorflow-models/coco-ssd        # model packages list tfjs-core/converter (+ a backend) as peer deps
```
```js
import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";
```
Lean builds can use `@tensorflow/tfjs-core` + `@tensorflow/tfjs-converter` + one backend
(`@tensorflow/tfjs-backend-webgl`). Node.js: `@tensorflow/tfjs-node` (native TF C API,
`tf.node.decodeImage`, `file://` model paths); `@tensorflow/tfjs-node-gpu` needs CUDA on Linux.

## Backends (`await tf.setBackend(name); await tf.ready()`)
| Backend | Package | Use |
|---|---|---|
| `webgl` | in the union bundle (default in browsers) | most models; up to ~100× faster than `cpu` |
| `webgpu` | `@tensorflow/tfjs-backend-webgpu` (import it, then `setBackend('webgpu')`) | newest GPUs (Chrome ≥ 113); inference-focused, not every op is implemented |
| `wasm` | `@tensorflow/tfjs-backend-wasm` + `setWasmPaths(prefix)` (script tag: `tf.wasm.setWasmPaths`) pointing at its `dist/*.wasm` files | small models (BlazeFace, FaceMesh) and devices without good WebGL; full fp32 precision |
| `cpu` | bundled | fallback/testing; slow and blocks the UI thread |
| `tensorflow` | `@tensorflow/tfjs-node` | Node.js |

Check with `tf.getBackend()`. On mobile WebGL may only have fp16 textures:
`tf.env().getBool('WEBGL_RENDER_FLOAT32_CAPABLE')`.

## Core rules (from the platform guide; break these and apps leak memory or freeze)
1. **Memory isn't garbage-collected on WebGL/WebGPU.** Wrap tensor math in `tf.tidy(() => ...)`
   (sync functions only) and `dispose()` anything that escapes. Watch `tf.memory().numTensors`
   in loops; it should stay flat.
2. **Read results asynchronously:** `await t.data()` / `await t.array()`, not `dataSync()`/`arraySync()`,
   inside UI or webcam loops.
3. **Warm up:** run one prediction on `tf.zeros(inputShape)` after loading. The first call compiles
   shaders and uploads weights and is much slower.
4. **Images:** `tf.browser.fromPixels(imgOrVideoOrCanvas)` returns **int32 `[h, w, 3]` RGB 0–255**.
   Models usually need float `[1, H, W, 3]` (**NHWC**) scaled to 0–1 or −1–1. Cross-origin images
   need `crossorigin="anonymous"` plus CORS headers, or the canvas is tainted and the read fails.
5. Graph models with control flow (e.g. detectors with NMS inside) need `await model.executeAsync(x)`;
   `predict()` throws and tells you so.

## Pretrained models (`@tensorflow-models/*`)
| Task | Package (latest) | Call | Output |
|---|---|---|---|
| Object detection, 80 COCO classes | `coco-ssd` 2.2.3 | `await cocoSsd.load({base: "lite_mobilenet_v2"})` → `model.detect(img, maxBoxes=20, minScore=0.5)` | `[{bbox: [x, y, w, h], class, score}]` |
| Classification, ImageNet 1000 | `mobilenet` 2.1.1 | `await mobilenet.load({version: 2, alpha: 1.0})` → `model.classify(img, topk=3)`; `model.infer(img, true)` = embedding | `[{className, probability}]` |
| Face detection (6 keypoints) | `face-detection` 1.0.3 | `createDetector(SupportedModels.MediaPipeFaceDetector, {runtime: "tfjs", maxFaces: 5, modelType: "short"})` → `estimateFaces(img)` | `[{box: {xMin, yMin, width, height}, keypoints: [{x, y, name}]}]` |
| Face mesh (468 pts; 478 with irises) | `face-landmarks-detection` 1.0.6 | `createDetector(SupportedModels.MediaPipeFaceMesh, {runtime: "tfjs", refineLandmarks: true})` → `estimateFaces` | `keypoints` |
| Body pose, 17 COCO kpts | `pose-detection` 2.1.3 | `createDetector(SupportedModels.MoveNet, {modelType: movenet.modelType.SINGLEPOSE_LIGHTNING})` → `estimatePoses(img)` | `[{score, keypoints: [{x, y, score, name}]}]` |
| Body pose, 33 kpts + 3D | `pose-detection` | `SupportedModels.BlazePose, {runtime: "tfjs", modelType: "full"}` | adds `keypoints3D`, `segmentation` |
| Hands, 21 kpts | `hand-pose-detection` 2.0.1 | `createDetector(SupportedModels.MediaPipeHands, {runtime: "tfjs", modelType: "full", maxHands: 2})` → `estimateHands` | `[{handedness, score, keypoints, keypoints3D}]` |
| Person segmentation | `body-segmentation` 1.0.2 | `SupportedModels.MediaPipeSelfieSegmentation` / `BodyPix` → `segmentPeople` | masks (`toBinaryMask`, `drawBokehEffect`) |
| Semantic segmentation | `deeplab` 0.2.2 | `deeplab.load({base: "pascal"})` → `segment(img)` | `{legend, segmentationMap}` |
| Portrait depth | `depth-estimation` 0.0.4 | `createEstimator(SupportedModels.ARPortraitDepth)` → `estimateDepth` | depth map |
| Few-shot classifier | `knn-classifier` 1.2.6 | `addExample(mobilenetEmbedding, label)` → `predictClass` | `{label, confidences}` |

All of them accept `<img>`, `<video>`, `<canvas>`, `ImageData` or a `tf.Tensor3D`. Keypoints are in
input-image pixels. `runtime: "mediapipe"` (where offered) loads the MediaPipe solution files
instead of TF.js graph models. Details and keypoint index lists: `references/pretrained-models.md`.

**Host weights yourself for anything real.** MobileNet/MoveNet/face/hand weights load from
`tfhub.dev` by default (it now redirects to Kaggle), and browsers have seen intermittent HTTP 403s
from it (tfjs issue #8595, Oct 2025). Download `model.json` + `*.bin` shards, serve them from your
own origin and pass `modelUrl` / `detectorModelUrl` / `landmarkModelUrl`. COCO-SSD loads from
`storage.googleapis.com/tfjs-models/...`.

## Canonical snippets

### Detect objects in an image or webcam and draw boxes (COCO-SSD)
```js
const model = await cocoSsd.load();                         // lite_mobilenet_v2 (fast); "mobilenet_v2" is more accurate
const preds = await model.detect(imgEl, 50, 0.4);           // [{bbox:[x,y,w,h], class, score}]
const ctx = canvas.getContext("2d");
canvas.width = imgEl.naturalWidth; canvas.height = imgEl.naturalHeight;
ctx.drawImage(imgEl, 0, 0); ctx.lineWidth = 3; ctx.strokeStyle = "lime"; ctx.font = "16px sans-serif";
for (const { bbox: [x, y, w, h], class: c, score } of preds) {
  ctx.strokeRect(x, y, w, h); ctx.fillStyle = "lime"; ctx.fillText(`${c} ${(score * 100) | 0}%`, x + 4, y + 16);
}
const counts = preds.reduce((m, p) => (m[p.class] = (m[p.class] || 0) + 1, m), {});   // {person: 4, car: 2}
```
A full page (upload + webcam + class filter + counts) is in `assets/starter.html`.

### Webcam loop pattern (any model)
```js
const video = document.querySelector("video");
video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
await video.play();
async function loop() {
  const result = await detector.estimatePoses(video);   // or model.detect(video), estimateHands, ...
  draw(result);                                          // draw on a <canvas> stacked over the video
  requestAnimationFrame(loop);                           // next frame only after this one finishes
}
loop();
```
Mirror selfie view with CSS (`transform: scaleX(-1)`) on both video and canvas, or use
`flipHorizontal: true` where the model offers it.

### Pose (MoveNet) with keypoint threshold
```js
const detector = await poseDetection.createDetector(poseDetection.SupportedModels.MoveNet,
  { modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING });   // MULTIPOSE_LIGHTNING: up to 6 people
const [pose] = await detector.estimatePoses(video);
const pts = pose ? pose.keypoints.filter(k => k.score > 0.3) : [];       // {x, y, score, name: "left_wrist"...}
```
Script tags for pose-detection: `tfjs-core`, `tfjs-converter`, `tfjs-backend-webgl`, then
`@tensorflow-models/pose-detection` (or the `tfjs` union bundle in place of the first three).

### Your own model (Keras / TensorFlow) → TF.js
```python
# Python, Keras 3 (verified): export an inference SavedModel, then convert to a graph model
model.export("saved_model")
```
```bash
pip install tensorflowjs   # see "Converter install" below
tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model saved_model web_model
```
```js
const model = await tf.loadGraphModel("web_model/model.json");   // fetches model.json then the .bin shards
const x = tf.tidy(() => tf.browser.fromPixels(img).resizeBilinear([224, 224]).toFloat().div(255).expandDims(0));
const y = model.predict(x); const probs = await y.data(); tf.dispose([x, y]);
```
- **Keras 3 + `tfjs.converters.save_keras_model` / `--input_format=keras` don't work** for TF.js
  Layers models. Verified: the Layers output fails to load (`An InputLayer should be passed
  either a batchInputShape or an inputShape`), and `--input_format=keras` only reads legacy
  HDF5 `.h5`. Use the SavedModel → graph model route above. Use `tf.loadLayersModel` only for
  models saved by TF.js itself or by tf_keras (Keras 2) HDF5.
- Graph models are inference-only. Layers models can keep training in the page (`model.fit`).
- Flags worth knowing: `--quantize_float16` / `--quantize_uint8` (smaller download),
  `--weight_shard_size_bytes` (default 4 MB shards), `--signature_name`, `--saved_model_tags`.

### Ultralytics YOLO in the browser (verified with YOLO26n)
```bash
yolo export model=yolo26n.pt format=onnx imgsz=640
onnx2tf -i yolo26n.onnx -o yolo26n_saved_model -osd -dgc      # -dgc is REQUIRED for TF.js
tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model yolo26n_saved_model yolo26n_web_model
```
Ultralytics `format="saved_model"` alone produces grouped convolutions, which TF.js can't run
(`Error in conv2d: depth of input (128) must match input depth for filter 1`). `-dgc`
(`--disable_group_convolution`) rewrites them as separable convs. The result takes
`images [1, 640, 640, 3]` and outputs `[1, 84, 8400]`. Decode it with `assets/yolo-tfjs.js`:
```js
const model = await tf.loadGraphModel("yolo26n_web_model/model.json");
const dets = await detectYOLO(model, imgEl, { conf: 0.25, iou: 0.5 });  // [{x1,y1,x2,y2,score,classId,label}]
```
On bus.jpg this matched Ultralytics' own boxes within a few pixels, with no tensor leak.
Ultralytics weights are **AGPL-3.0**. For an ONNX-native alternative, use ONNX Runtime Web or
OpenCV.js `readNetFromONNX` (opencv-js skill).

### Transfer learning in the page (MobileNet embeddings + KNN)
```js
const net = await mobilenet.load({ version: 2, alpha: 1.0 });
const knn = knnClassifier.create();
const emb = t => net.infer(t, true);                       // embedding vector
knn.addExample(emb(webcamFrameA), "thumbs-up");             // repeat for several frames per class
const { label, confidences } = await knn.predictClass(emb(frame), 3);
```
Dispose the tensors `infer` returns, or call it inside `tf.tidy`.

### Tensor ⇄ canvas, image ops
```js
const t = tf.browser.fromPixels(canvas);                    // int32 [h,w,3]; fromPixels(x, 4) keeps alpha
await tf.browser.toPixels(t.toFloat().div(255), outCanvas); // float 0–1 or int 0–255; [h,w,1|3|4]
tf.image.resizeBilinear(t, [h, w]); tf.image.cropAndResize(batch, boxes, boxInd, [h, w]);
tf.image.flipLeftRight(batch); tf.image.rgbToGrayscale(t); tf.image.nonMaxSuppressionAsync(boxes, scores, maxOut, iou, scoreThr);
```

### Save / load (Layers models)
`model.save("indexeddb://name" | "localstorage://name" | "downloads://name" | "http://server/upload" | "file:///path")`,
`tf.loadLayersModel("indexeddb://name")`. `tf.io.browserFiles([jsonFile, binFile])` loads files the
user picks in an `<input type=file>`.

## Converter install (verified, Python 3.11)
`pip install tensorflowjs==4.22.0` **doesn't resolve on Python 3.13**; use a Python 3.11 venv. If the
import fails with a protobuf "gencode 6.31.1 runtime 5.29.6" error, pin `pip install "ydf==0.15.0"`.
Doing the YOLO step in the same venv also needs `onnx2tf<1.29`, `tf_keras==2.19.0` and
`protobuf==6.31.1` (`pip install --no-deps protobuf==6.31.1` last). Keep this venv separate from
your training environment. The converter pulls its own TensorFlow.

## Gotchas (old code online)
| Don't write | Write |
|---|---|
| `tf.fromPixels(img)` | `tf.browser.fromPixels(img)` |
| `tf.loadModel(url)` / `tf.loadFrozenModel(...)` | `tf.loadLayersModel(url)` or `tf.loadGraphModel(url)` |
| `tf.toPixels(...)` | `await tf.browser.toPixels(t, canvas)` |
| `model.predict` on a graph with control flow | `await model.executeAsync(x)` |
| `x.dataSync()` in a render loop | `await x.data()` |
| CDN URL without a version (`@tensorflow/tfjs`) | pinned `@tensorflow/tfjs@4.22.0` |
| `posenet`, `blazeface`, `facemesh`, `body-pix` (deprecated), `handpose` (superseded) | `pose-detection`, `hand-pose-detection`, `face-detection`, `face-landmarks-detection`, `body-segmentation` |
| loading weights from tfhub.dev in production | self-host and pass `modelUrl` |

## Workflow rules for Claude
1. Ask or decide: off-the-shelf model (table above) vs. user's own model (convert) vs. YOLO (recipe above).
2. Pin every CDN version; prefer self-hosted model files; serve over http(s), never `file://`.
3. In every loop: `tf.tidy`/`dispose`, async reads, one inference in flight at a time, and log
   `tf.memory().numTensors` while developing.
4. Warm up after load; show a loading state; report `tf.getBackend()`.
5. Test the page in headless Chromium (Playwright) before handing it over: no console errors, a
   flat tensor count, expected detections on a sample image.
6. Coordinates: COCO-SSD bbox is `[x, y, width, height]`; face boxes are `{xMin, yMin, width, height}`;
   keypoints are pixel `{x, y}`. Scale them if the canvas is displayed at a different size.

## References in this skill
- `references/pretrained-models.md`: per-model configs, outputs and keypoint index lists.
- `references/api-cheatsheet.md`: tensors, ops, models, backends, memory and I/O API.
- `references/converter.md`: `tensorflowjs_converter` formats/flags and the verified conversion recipes.
- `references/sources.md`: URLs scraped and verification log.
- `assets/starter.html`: COCO-SSD upload + webcam detection page (tested).
- `assets/yolo-tfjs.js`: YOLO letterbox + decode + NMS for converted Ultralytics models (tested).
