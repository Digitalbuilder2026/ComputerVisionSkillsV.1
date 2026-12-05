# Converting models to TensorFlow.js

Sources: https://github.com/tensorflow/tfjs/tree/master/tfjs-converter (README),
https://www.tensorflow.org/js/tutorials/conversion/import_keras, and the onnx2tf CLI help.
Recipes marked **verified** were run on 2026-12-05 (tensorflowjs 4.22.0, TensorFlow 2.19.0,
Keras 3.16, onnx2tf 1.28.8, ultralytics 8.4.227) and loaded in headless Chromium with TF.js 4.22.0.

## Install
```bash
python3.11 -m venv tfjs-conv && . tfjs-conv/bin/activate      # 3.13 fails to resolve; 3.11 works
pip install tensorflowjs==4.22.0                               # pulls TF 2.19, tf_keras, jax, TF-DF
python -c "import tensorflowjs"                                # if protobuf "gencode 6.31.1 runtime 5.29.6": pip install "ydf==0.15.0"
```
The README warns that the converter pulls its own TensorFlow, so keep it in its own venv.
`pip install tensorflowjs[wizard]` adds `tensorflowjs_wizard` (interactive; `--dryrun` prints the command).

## Format table
| `--input_format` | `--output_format` | Load in JS with |
|---|---|---|
| `tf_saved_model` | `tfjs_graph_model` (default) | `tf.loadGraphModel` (inference only, fastest) |
| `keras` (HDF5 `.h5` only) | `tfjs_layers_model` (default) or `tfjs_graph_model` | `tf.loadLayersModel` / `tf.loadGraphModel` |
| `keras_saved_model` | `tfjs_layers_model` | `tf.loadLayersModel` |
| `tf_hub` | `tfjs_graph_model` | `tf.loadGraphModel` |
| `tf_frozen_model` (deprecated) + `--output_node_names` | `tfjs_graph_model` | `tf.loadGraphModel` |
| `tfjs_layers_model` | `keras` / `keras_saved_model` / `tfjs_layers_model` (re-shard / quantize) | Python or JS |

Flags: `--signature_name` (default `serving_default`), `--saved_model_tags` (default `serve`),
`--quantize_float16[=nodes]`, `--quantize_uint8[=nodes]`, `--quantize_uint16[=nodes]` (wildcards
allowed; bare flag = all weights), `--weight_shard_size_bytes` (default 4194304),
`--strip_debug_ops` (default True), `--control_flow_v2`, `--metadata`,
`--use_structured_outputs_names`. Output folder: `model.json` + `group1-shardNofM.bin`. Serve
them together and keep them in the same folder.

## Recipe A: Keras 3 model (verified)
```python
model.export("saved_model")                # Keras 3 inference SavedModel (serving_default signature)
```
```bash
tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model saved_model web_model
```
```js
const m = await tf.loadGraphModel("web_model/model.json");   // m.inputs[0].shape -> [-1, H, W, C]
```
Max abs difference vs. Keras `predict`: 3e-8. Things that **failed** with Keras 3:
- `tensorflowjs_converter --input_format=keras model.keras ...` → `OSError: file signature not found`
  (expects HDF5).
- `tensorflowjs.converters.save_keras_model(keras3_model, dir)` writes files, but
  `tf.loadLayersModel` throws `An InputLayer should be passed either a batchInputShape or an inputShape`.
If you need a trainable Layers model in the browser, build the model with `tf_keras` (Keras 2) and
save `.h5`, or define and train it in TF.js directly.

## Recipe B: Ultralytics YOLO (YOLO26 / YOLO11 detect), verified with yolo26n
```bash
yolo export model=yolo26n.pt format=onnx imgsz=640                   # opset auto; output (1, 84, 8400)
pip install "onnx2tf>=1.26.3,<1.29.0" "tf_keras==2.19.0" sng4onnx onnx_graphsurgeon ai-edge-litert
pip install --no-deps "protobuf==6.31.1"                             # onnx2tf/onnx need protobuf 6 gencode
onnx2tf -i yolo26n.onnx -o yolo26n_saved_model -osd -dgc             # -osd signature defs, -dgc no group conv
tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model \
    yolo26n_saved_model yolo26n_web_model                            # ~9.8 MB in 3 shards
```
- Graph model: input `images [1, 640, 640, 3]` float32 RGB 0–1 (NHWC); output `[1, 84, 8400]`.
  Decode with `assets/yolo-tfjs.js` (letterbox 114 → predict → transpose → per-class NMS → un-letterbox).
- `yolo export format=saved_model` also works, but its SavedModel keeps **grouped convolutions**,
  and TF.js then fails with `Error in conv2d: depth of input (128) must match input depth for
  filter 1`. Ultralytics only passes `disable_group_convolution` for Edge TPU exports, so run
  `onnx2tf -dgc` yourself as above.
- Accuracy check (bus.jpg): TF.js gave bus 0.90, person 0.86/0.85/0.84/0.55 vs. Ultralytics
  0.88, 0.87/0.86/0.85/0.66, with the same 5 objects and boxes within a few pixels (small
  differences come from Ultralytics' minimal-padding letterbox). No tensor leak per call.
- Speed: ~1.9 s/frame on headless Chromium's software WebGL; expect tens of ms on a real GPU.
  Export at `imgsz=320` for faster webcam use (change `size` in `detectYOLO`).
- Segmentation/pose YOLO variants need their own decoders (extra mask/keypoint channels).
- License: Ultralytics weights and code are AGPL-3.0.

## Recipe C: TF Hub / Kaggle Models
```bash
tensorflowjs_converter --input_format=tf_hub 'https://tfhub.dev/google/imagenet/mobilenet_v1_100_224/classification/1' web_model
```
Models already published in TF.js format can be loaded directly with
`tf.loadGraphModel(url, { fromTFHub: true })`. Self-host them for production (intermittent 403s
reported in tfjs issue #8595).

## PyTorch models
There's no direct PyTorch → TF.js converter. Use `torch.onnx.export` → `onnx2tf -osd -dgc` →
`tensorflowjs_converter` (Recipe B steps), or skip TF.js and run the ONNX file with ONNX Runtime
Web or OpenCV.js.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `Unsupported Ops in the model` during conversion | Check the op list (tfjs-converter/docs/supported_ops.md); simplify the model or use ONNX Runtime Web |
| `This execution contains the node ... dynamic op` | Use `await model.executeAsync(x)` |
| conv2d input-depth mismatch | Grouped conv: reconvert with `onnx2tf -dgc` |
| 404 on `group1-shard*.bin` | Shards must sit next to `model.json`; check server MIME/paths |
| CORS error loading the model | Serve from the same origin or send `Access-Control-Allow-Origin` |
| Wrong predictions | Check NHWC vs NCHW, RGB vs BGR, 0–1 vs 0–255 vs −1–1 and the resize method |
