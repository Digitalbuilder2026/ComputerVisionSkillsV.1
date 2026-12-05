# Sources and verification — TensorFlow.js skill

Fetched 2026-12-05 (Firecrawl scrape, plus raw README files from the official GitHub repos):
- https://www.tensorflow.org/js/guide/platform_environment — backends, memory, precision, warm-up, flags
- https://www.tensorflow.org/js/guide/save_load — save/load schemes, IOHandlers
- https://www.tensorflow.org/js/tutorials/conversion/import_keras — Keras import
- https://js.tensorflow.org/api/latest/ — API reference (names cross-checked in the 4.22.0 `.d.ts` files)
- https://github.com/tensorflow/tfjs — README (packages, backends)
- https://github.com/tensorflow/tfjs/tree/master/tfjs-converter — converter formats, flags, loading
- https://github.com/tensorflow/tfjs/tree/master/tfjs-backend-webgpu, …/tfjs-backend-wasm, …/tfjs-node
- https://github.com/tensorflow/tfjs-models — model list; READMEs of coco-ssd, mobilenet, face-detection
  (+ src/tfjs), face-landmarks-detection (+ src/tfjs), pose-detection (+ src/movenet),
  hand-pose-detection (+ src/tfjs), body-segmentation, deeplab, depth-estimation (+ src/ar_portrait_depth),
  knn-classifier; deprecation notes in blazeface, posenet, body-pix
- https://github.com/tensorflow/tfjs/issues/8595 — tfhub.dev/Kaggle 403s in browsers (Oct 2025)
- npm registry (versions, dates, peer deps): @tensorflow/tfjs 4.22.0 (2024-10-21), coco-ssd 2.2.3,
  mobilenet 2.1.1, face-detection 1.0.3, pose-detection 2.1.3, hand-pose-detection 2.0.1,
  face-landmarks-detection 1.0.6, body-segmentation 1.0.2, depth-estimation 0.0.4, deeplab 0.2.2,
  knn-classifier 1.2.6; @mediapipe/tasks-vision 1.3.0 (2026-12-03); facemesh marked deprecated on npm
- PyPI: tensorflowjs 4.22.0

## Verified in headless Chromium (Playwright, TF.js 4.22.0, webgl backend via SwiftShader)
- `assets/starter.html` (CDN URLs routed to the same npm files): model loads, warm-up, upload of
  Ultralytics bus.jpg → `{"person":2,"bus":1}` with lite_mobilenet_v2 at minScore 0.5, no errors.
- API snippets: fromPixels (int32 [h,w,3]; 4 channels), tidy preprocessing with zero leaked tensors,
  toPixels with float input, flipLeftRight/rgbToGrayscale/cropAndResize shapes, nonMaxSuppressionAsync,
  Layers model save/load via `indexeddb://`, WASM backend via `tf.wasm.setWasmPaths`,
  `WEBGL_RENDER_FLOAT32_CAPABLE`.
- Keras 3 → `model.export` → `tf_saved_model` → graph model: max abs diff 3e-8 vs. Keras.
  Keras 3 → `save_keras_model` → Layers model: fails to load (documented in converter.md).
- YOLO26n → ONNX → `onnx2tf -osd -dgc` → graph model + `assets/yolo-tfjs.js`: same 5 detections as
  Ultralytics on bus.jpg, no tensor leak. Without `-dgc` it fails (grouped conv).

## Not verifiable here
tfhub.dev and cdn.jsdelivr.net are blocked by this sandbox's network policy, so MobileNet, MoveNet,
face/hand detectors and body segmentation weren't executed. Their configs and outputs come from the
READMEs and type definitions above. WebGPU isn't available in headless Chromium here
(`navigator.gpu` undefined).
