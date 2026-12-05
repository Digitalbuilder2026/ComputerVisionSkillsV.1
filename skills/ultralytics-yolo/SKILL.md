---
name: ultralytics-yolo
description: Detect, segment, classify, track, count and estimate pose/depth with Ultralytics YOLO (YOLO26, YOLO11) in Python or the `yolo` CLI — "find every person/car in this photo or video", counting objects crossing a line, tracking IDs across frames, training on a custom dataset, validating mAP, and exporting to ONNX/TensorRT/CoreML/TFLite/OpenVINO. Use whenever the user mentions YOLO, Ultralytics, object detection on images/video/webcam, custom-dataset training, or exporting a detector for deployment.
---

# Ultralytics YOLO — `ultralytics` 8.4.x, YOLO26

Grounded in the official docs at https://docs.ultralytics.com (scraped 2026-12-05) and verified
against `ultralytics==8.4.227` + `torch 2.15 (CPU)`: pretrained download, predict, `nms=False`,
tracking, ONNX export shapes, 1-epoch train + val on `coco8.yaml`. See `references/sources.md`.

**Model to use by default: YOLO26** (released Jan 2026; the only family covering all seven tasks).
YOLO11 is the mature alternative. YOLO27 is announced but **not released** — don't reference its weights.

| Task | YOLO26 weights (n/s/m/l/x) | Result field |
|---|---|---|
| Detect (80 COCO classes) | `yolo26n.pt` … `yolo26x.pt` | `r.boxes` |
| Instance segmentation | `yolo26n-seg.pt` | `r.masks`, `r.boxes` |
| Semantic segmentation (Cityscapes, 19 cls) | `yolo26n-sem.pt` | `r.semantic_mask` |
| Monocular depth | `yolo26n-depth.pt` | `r.depth` |
| Classification (ImageNet, 1000) | `yolo26n-cls.pt` | `r.probs` |
| Pose (17 COCO keypoints) | `yolo26n-pose.pt` | `r.keypoints`, `r.boxes` |
| Oriented boxes (DOTA, 15) | `yolo26n-obb.pt` | `r.obb` |
| Open vocabulary (text prompts) | YOLOE-26 / YOLO-World | see docs.ultralytics.com/models/yoloe |

Pick the size by budget: `n` (2.4M params, ~39 ms CPU ONNX) → `x` (55.7M, ~526 ms). On a laptop
CPU or Claude's cloud shell use `n`/`s`. Weights auto-download from GitHub releases on first use.

## Install

```bash
pip install ultralytics                       # pulls torch, opencv-python, etc.
pip install "onnx>=1.12.0,<2.0.0" onnxruntime "onnxslim>=0.1.82"   # for ONNX export
pip install "lap>=0.5.12" "shapely>=2.0.0"   # lap: model.track(); shapely: solutions (counting, zones)
```
Ultralytics tries to auto-install missing extras at runtime ("AutoUpdate"); in sandboxes or offline
environments that is **skipped** and export/track/solutions fail with `No module named 'onnx'` / `'lap'` / `'shapely'`.
Install them up front. In Claude's cloud shell (no GPU) install CPU torch first to save space:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
On a Mac use `device="mps"`; NVIDIA `device=0`; default picks the best available.

**License:** Ultralytics code and weights are **AGPL-3.0** (enterprise license available). Mention
this when the user is building a closed-source/commercial product.

## Predict

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
results = model("bus.jpg")                     # list[Results]; also model.predict(...)
r = results[0]
for box in r.boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(r.names[int(box.cls)], float(box.conf), (x1, y1, x2, y2))

r.save(filename="annotated.jpg")              # draws boxes/labels
annotated_bgr = r.plot()                      # NumPy BGR array for OpenCV
summary = r.summary()                         # [{'name','class','confidence','box':{x1,y1,x2,y2}}]
```
Sources accepted: path, URL, directory, glob, list, `.txt` of paths, video file, webcam index `0`,
RTSP/HTTP stream, YouTube URL, PIL image, **NumPy BGR array** (OpenCV frame), torch tensor.

Key arguments (defaults): `conf=0.25`, `iou=0.5`, `imgsz=640` (int or `(h, w)`), `classes=None`
(e.g. `[0]` = person, `[0, 2]` = person+car), `max_det=300`, `device=None`, `stream=False`,
`vid_stride=1`, `rect=True`, `agnostic_nms=False`, `retina_masks=False`, `save=False`
(True by default in CLI), `save_txt`, `save_crop`, `show=False`, `verbose=True`,
`nms=None` (YOLO26: `False` = NMS-free one-to-one head), `quantize=None` (16 = FP16; replaces
deprecated `half`), `tile=False` (high-res tiling), `embed=[layer]`.

Result objects (all torch tensors; `.cpu().numpy()` or `r.numpy()` to convert):
- `r.boxes`: `.xyxy`, `.xywh`, `.xyxyn`, `.xywhn`, `.conf`, `.cls`, `.id` (tracking only, else `None`)
- `r.masks`: `.data` (N,H,W uint8), `.xy` (polygons in pixels), `.xyn`
- `r.keypoints`: `.xy` (N,K,2), `.xyn`, `.conf`
- `r.probs`: `.top1`, `.top5`, `.top1conf`, `.data`
- `r.obb`: `.xywhr`, `.xyxyxyxy`, `.conf`, `.cls`
- `r.orig_img` (BGR), `r.orig_shape` (h, w), `r.names` {id: name}, `r.speed` (ms), `r.path`
- Exports: `r.summary()`, `r.to_json()`, `r.to_df()` (needs pandas), `r.to_csv()`

### Count objects in an image
```python
from collections import Counter
r = model("street.jpg", conf=0.35)[0]
counts = Counter(r.names[int(c)] for c in r.boxes.cls)   # Counter({'person': 4, 'car': 2})
```

### Video file (memory-safe) and writing an annotated video
```python
import cv2
cap = cv2.VideoCapture("in.mp4")
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30
out = cv2.VideoWriter("out.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
for r in model("in.mp4", stream=True, classes=[0, 2], verbose=False):   # generator: one Results per frame
    out.write(r.plot())
out.release(); cap.release()
```
Always use `stream=True` for videos/streams — otherwise every frame's Results is kept in memory.

## Track (persistent IDs)

```python
results = model.track("in.mp4", stream=True, tracker="bytetrack.yaml")   # whole video
# frame-by-frame (e.g. you own the cv2 loop): persist=True keeps state between calls
r = model.track(frame, persist=True)[0]
ids = r.boxes.id.int().tolist() if r.boxes.id is not None else []
```
Trackers: `tracktrack.yaml` (default), `botsort.yaml` (moving camera, optional ReID),
`bytetrack.yaml` (fastest baseline), `ocsort.yaml`, `deepocsort.yaml`, `fasttrack.yaml`.
Use `persist=True` only for consecutive frames of one stream; new model instance per stream/thread.

## Solutions (ready-made apps): counting, heatmaps, speed, zones

```python
import cv2
from ultralytics import solutions
counter = solutions.ObjectCounter(model="yolo26n.pt", region=[(20, 400), (1080, 400)],  # 2 pts = line, 3+ = polygon
                                  classes=[0], show=False, verbose=False)
cap = cv2.VideoCapture("in.mp4")
while True:
    ok, im0 = cap.read()
    if not ok: break
    res = counter(im0)                 # res.plot_im (annotated), res.in_count, res.out_count, res.classwise_count
```
Also: `Heatmap`, `RegionCounter`, `SpeedEstimator`, `DistanceCalculation`, `QueueManager`,
`ParkingManagement`, `TrackZone`, `ObjectBlurrer`, `ObjectCropper`, `AIGym` (pose reps),
`InstanceSegmentation`, `VisionEye`, `SecurityAlarm`, `Analytics`. CLI: `yolo solutions count source=video.mp4`.

## Train on a custom dataset

Dataset layout (YOLO format): `images/{train,val}/*.jpg` + `labels/{train,val}/*.txt`, one label
file per image, one row per object: `class x_center y_center width height`, **normalized 0–1**.
```yaml
# data.yaml
path: /abs/path/to/dataset   # root
train: images/train
val: images/val
names:
  0: helmet
  1: no-helmet
```
```python
model = YOLO("yolo26n.pt")                    # start from pretrained (recommended)
model.train(data="data.yaml", epochs=100, imgsz=640, batch=16, device="mps", patience=50)
metrics = model.val()                          # metrics.box.map (50-95), .map50, .mp, .mr
best = YOLO("runs/detect/train/weights/best.pt")
```
Outputs go to `runs/<task>/<name>` (`weights/best.pt`, `last.pt`, `results.csv`, plots).
Resume: `YOLO("runs/detect/train/weights/last.pt").train(resume=True)`. Optimizer `auto` picks
MuSGD for long runs, AdamW for short. CPU training is only viable for tiny smoke tests
(`epochs=1, imgsz=160, fraction=0.1`); real training belongs on a GPU or Apple-silicon Mac.
Smoke-test with the built-in `coco8.yaml` (8 images, auto-downloads).

## Export for deployment

```python
model.export(format="onnx", imgsz=640)                 # -> yolo26n.onnx, output (1, 84, 8400): needs NMS
model.export(format="onnx", imgsz=640, nms=False)      # YOLO26 NMS-free: output (1, 300, 6) = x1,y1,x2,y2,score,cls
model.export(format="onnx", dynamic=True, quantize=16) # dynamic shapes, FP16
YOLO("yolo26n.onnx")("bus.jpg")                        # exported models predict through the same API
```
Formats (`format=`): `torchscript`, `onnx`, `openvino`, `engine` (TensorRT), `coreml`, `coreai`,
`saved_model`, `pb`, `litert` (.tflite), `edgetpu`, `ncnn`, `mnn`, `paddle`, `rknn`, `executorch`,
`imx`, `hailo`, `qnn`, `axelera`, `deepx`, `ascend`, `xilinx`, `stedgeai`, `nxp`.
**There is no `tfjs` export in the current docs** — for the browser, export ONNX and use ONNX
Runtime Web or OpenCV.js `readNetFromONNX` (see opencv-js skill), or convert for TF.js with
`onnx2tf -i yolo26n.onnx -o sm -osd -dgc` → `tensorflowjs_converter --input_format=tf_saved_model`
(the `-dgc` flag is required; `format="saved_model"` keeps grouped convs that TF.js can't run;
verified recipe and decoder in the tensorflow-js skill). Output-tensor details: `references/export-and-onnx.md`.

## CLI equivalents
```bash
yolo predict model=yolo26n.pt source=bus.jpg conf=0.4 classes=0
yolo track model=yolo26n.pt source=video.mp4 tracker=bytetrack.yaml
yolo train model=yolo26n.pt data=data.yaml epochs=100 imgsz=640
yolo val model=runs/detect/train/weights/best.pt data=data.yaml
yolo export model=yolo26n.pt format=onnx nms=False
```

## Workflow rules for Claude
1. Default to `yolo26n.pt` for detection; change suffix for other tasks. Don't invent weight names.
2. Ultralytics images in/out are **BGR** when NumPy (`r.plot()`, `r.orig_img`); PIL inputs are RGB.
3. Use `stream=True` for any video; `persist=True` only for frame-by-frame tracking.
4. In headless environments never use `show=True`; save files (`r.save()`, `save=True`) and return paths.
5. Report results as data (`r.summary()`, counts) plus an annotated image.
6. Before export/track/solutions, ensure `onnx`/`onnxruntime`/`onnxslim`/`lap`/`shapely` are installed.
7. For training requests, first validate the dataset structure and `data.yaml`; run a 1-epoch smoke test before a long run.

## References in this skill
- `references/predict-train-args.md` — full argument tables (predict, train, augmentation).
- `references/export-and-onnx.md` — export formats/args and raw output decoding without Ultralytics.
- `references/sources.md` — scraped URLs, verification log.
