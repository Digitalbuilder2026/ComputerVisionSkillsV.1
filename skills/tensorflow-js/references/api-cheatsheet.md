# TensorFlow.js 4.22 API cheat-sheet (vision-relevant)

From https://js.tensorflow.org/api/latest/ and the guides at https://www.tensorflow.org/js/guide.
Names checked against the `@tensorflow/tfjs@4.22.0` type definitions; the browser calls were
run in headless Chromium.

## Setup / environment
```js
await tf.ready();                       // backend initialized
tf.getBackend();                        // "webgl" | "webgpu" | "wasm" | "cpu" | "tensorflow"
await tf.setBackend("wasm");            // then await tf.ready()
tf.wasm.setWasmPaths("/static/tfjs-wasm/");   // script-tag build; npm: import { setWasmPaths } from "@tensorflow/tfjs-backend-wasm"
tf.env().getBool("WEBGL_RENDER_FLOAT32_CAPABLE");
tf.enableProdMode();                    // skip validation / NaN checks
tf.memory();                            // { numTensors, numBytes, numDataBuffers, unreliable }
tf.profile(() => ...); await tf.time(() => ...);
```

## Tensors
```js
tf.tensor(values, shape?, dtype?)  tf.tensor1d/2d/3d/4d  tf.scalar  tf.zeros/ones/fill  tf.zerosLike
tf.range  tf.linspace  tf.randomNormal/Uniform
t.shape  t.dtype ("float32" | "int32" | "bool" | "complex64" | "string")  t.rank  t.size
await t.data()  await t.array()  t.dataSync()  t.arraySync()   // prefer async in UI code
t.dispose()  tf.dispose([a, b])  tf.tidy(() => {...})  tf.keep(t)
t.clone()  t.toFloat()  t.toInt()  t.cast("float32")  t.reshape  t.expandDims(0)  t.squeeze()
t.transpose(perm)  t.slice(begin, size)  tf.split  tf.concat  tf.stack  tf.unstack  t.pad(paddings, value)
tf.gather(t, indices, axis)  tf.where(cond, a, b)  t.clipByValue(lo, hi)
t.add/sub/mul/div  t.max(axis)  t.argMax(axis)  t.mean  t.sum  tf.softmax  tf.sigmoid  tf.topk(t, k)
```

## Browser / image I/O
```js
tf.browser.fromPixels(source, numChannels = 3)    // source: img | video | canvas | ImageData | ImageBitmap | {data,width,height}
                                                  // -> int32 [h, w, c] RGB(A) 0–255
await tf.browser.fromPixelsAsync(source)          // ImageBitmap path when WRAP_TO_IMAGEBITMAP is set
await tf.browser.toPixels(t, canvas?)             // t: [h,w] | [h,w,1|3|4]; float 0–1 or int 0–255 -> Uint8ClampedArray
tf.browser.draw(t, canvas)                        // GPU-side draw (webgl/webgpu)
```
Typical preprocessing:
```js
const x = tf.tidy(() => tf.browser.fromPixels(img)
  .resizeBilinear([224, 224])            // or tf.image.resizeBilinear(img, size, alignCorners=false, halfPixelCenters=false)
  .toFloat().div(255)                    // [0,1]; for [-1,1]: .div(127.5).sub(1)
  .expandDims(0));                       // [1, 224, 224, 3] NHWC
```

## tf.image
`resizeBilinear(images, [h, w], alignCorners?, halfPixelCenters?)` · `resizeNearestNeighbor` (masks/labels) ·
`cropAndResize(image4d, boxes [[y1,x1,y2,x2] normalized], boxInd int32, [h, w], method?, extrapolation?)` ·
`flipLeftRight(image4d)` · `rotateWithOffset(image4d, radians, fill?, center?)` · `rgbToGrayscale` ·
`grayscaleToRGB` · `transform(image4d, transforms, interp?, fill?, value?, outputShape?)` ·
`nonMaxSuppression(boxes [[y1,x1,y2,x2]], scores, maxOut, iou=0.5, scoreThr=-inf)` and
`nonMaxSuppressionAsync` (use this in the browser) · `nonMaxSuppressionWithScore[Async]` (soft-NMS) ·
`nonMaxSuppressionPadded[Async]` · `threshold(image, method="binary", inverted?, threshValue?)`.

## Models
```js
const g = await tf.loadGraphModel(url | ioHandler, { fromTFHub?, requestInit?, onProgress? });  // converted SavedModel/TF Hub
g.inputs / g.outputs                     // [{ name, shape, dtype }]
g.predict(x)  g.execute(x, outputNames?) await g.executeAsync(x)   // executeAsync for control flow
g.dispose()

const l = await tf.loadLayersModel(url | "indexeddb://name" | tf.io.browserFiles([json, ...bins]));
l.summary()  l.predict(x)  l.layers  l.getLayer(name)
l.compile({ optimizer: tf.train.adam(1e-3), loss: "categoricalCrossentropy", metrics: ["accuracy"] });
await l.fit(xs, ys, { epochs, batchSize, validationSplit, callbacks: { onEpochEnd } });
await l.save("indexeddb://name" | "localstorage://name" | "downloads://name" | "http(s)://..." | "file://...");
```
Build models: `tf.sequential({ layers: [...] })`, `tf.model({ inputs, outputs })`, layers
`tf.layers.conv2d`, `maxPooling2d`, `dense`, `dropout`, `flatten`, `globalAveragePooling2d`,
`batchNormalization`, `depthwiseConv2d`. Transfer learning: load MobileNet as a Layers/Graph
model, take an intermediate output, and train a small head on it.

## Memory and performance checklist
- `tf.tidy` for sync blocks. `dispose()` outputs and anything a model package returns as a tensor.
- Keep exactly one `await model.detect/estimate...` in flight per frame.
- Warm up with `tf.zeros(inputShape)`. Reuse the same input size to avoid shader recompiles.
- Smaller input (e.g. 320 instead of 640 for YOLO) is the main speed control. The model must be
  exported at that size.
- On a "GPU stall due to ReadPixels" console warning: that's the GPU→CPU read in `data()`; it's
  expected once per frame.
- Web Workers + `OffscreenCanvas` keep heavy inference off the UI thread (webgl works in workers
  in Chromium).

## Node.js (`@tensorflow/tfjs-node`)
```js
const tf = require("@tensorflow/tfjs-node");
const img = tf.node.decodeImage(fs.readFileSync("in.jpg"), 3);     // int32 [h,w,3]
const model = await tf.loadGraphModel("file://./web_model/model.json");
const jpg = await tf.node.encodeJpeg(uint8Tensor);
```
