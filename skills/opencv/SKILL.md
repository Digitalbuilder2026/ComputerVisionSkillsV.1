---
name: opencv
description: Write Python (cv2) computer-vision code with OpenCV 5.x — reading/writing images and video, color conversion, resizing, filtering, edges, thresholding, contours, morphology, drawing and text, feature matching and homography, camera calibration, face detection (YuNet), QR/ArUco, tracking, background subtraction, and running ONNX models with cv2.dnn. Use whenever the user asks for OpenCV/cv2 code or a Python image/video processing task such as "find edges", "detect faces", "count objects", "read frames from a video", "warp/align images", or "run this ONNX model on CPU". Not for browser code (use the opencv-js skill).
---

# OpenCV (Python, `cv2`) — 5.x

Grounded in the official docs at https://docs.opencv.org/5.x/ and the OpenCV wiki
migration pages (scraped 2026-12-05). Current release: **OpenCV 5.1.0** (Nov 2026);
pip wheel `opencv-python` 5.1.0.95. See `references/sources.md`.

**OpenCV 5 broke things that older tutorials (and your training data) assume.** Before
writing code, read the "5.x gotchas" table below. When in doubt, check the installed
version (`cv2.__version__`) and introspect (`help(cv2.fn)`, `hasattr(cv2, "X")`) — the
docstrings are generated from the C++ headers and are authoritative.

## Install — pick exactly ONE wheel

| Package | Contents | Use when |
|---|---|---|
| `opencv-python` | main modules + GUI (`imshow`) | desktop scripts with windows |
| `opencv-python-headless` | main modules, no GUI | servers, Docker, Claude's cloud shell, CI |
| `opencv-contrib-python` | main + contrib + GUI | need Haar cascades, HOG, `cv2.ml`, KCF/CSRT trackers, SURF/AKAZE/BRISK, `ximgproc` |
| `opencv-contrib-python-headless` | main + contrib, no GUI | same, headless |

Never install two of these side by side — they all provide `cv2` and clobber each other.
In a headless environment `cv2.imshow` fails: write images with `cv2.imwrite` and show the file.

## 5.x gotchas (verified against the 5.1 wheel)

| You may be tempted to write | In 5.x | Do this instead |
|---|---|---|
| `cv2.CascadeClassifier(cv2.data.haarcascades + ...)` | **Not in the main wheel** (moved to contrib `xobjdetect`) | Prefer `cv2.FaceDetectorYN` (YuNet ONNX). Or install `opencv-contrib-python` |
| `cv2.HOGDescriptor()` people detector | Contrib only | Use YOLO (ultralytics skill) or an ONNX detector via `cv2.dnn` |
| `cv2.ml.SVM_create()`, `cv2.ml.KNearest_create()` | `cv2.ml` moved to contrib | scikit-learn (official recommendation) |
| `cv2.dnn.readNetFromCaffe / readNetFromDarknet` | **Removed** in 5.0 | Convert to ONNX → `cv2.dnn.readNetFromONNX` |
| `cv2.dnn.readNetFromTensorflow` | **Removed** in 5.1 | Convert with tf2onnx; ONNX and TFLite still load |
| `engine=cv2.dnn.ENGINE_CLASSIC / ENGINE_NEW` | Classic engine removed in 5.1 | Enum is now `ENGINE_AUTO` (default), `ENGINE_OPENCV`, `ENGINE_ORT` |
| `cv2.TrackerKCF_create`, `TrackerCSRT_create` | Contrib only | Main wheel has `TrackerMIL`, `TrackerNano`, `TrackerVit`, `TrackerDaSiamRPN` |
| `cv2.AKAZE_create`, `KAZE_create`, `BRISK_create`, SURF | Moved to contrib (`cv2.xfeatures2d.*`) | Main wheel: `SIFT_create`, `ORB_create`, `FastFeatureDetector_create`, `MSER_create`, `GFTT`, plus learned `ALIKED`, `DISK`, `XFeat`, `LightGlueMatcher` |
| `if cap.get(prop) == 0:` to detect unsupported | Unsupported props now return **-1** | `if cap.get(prop) < 0:` |
| `cv2.FONT_HERSHEY_*` text looks the same as 4.x | Still works, but now rendered with TrueType (Rubik font) — size/look differ | For Unicode/custom fonts use `cv2.FontFace` (see below) |
| `INTER_NEAREST` pixel-exact baselines from 4.x | Nearest now matches Pillow; warp bilinear/bicubic numerics changed slightly | Regenerate golden images |
| 1-D NumPy array becomes an Nx1 Mat | Now a true 1-D Mat | Use `.total()` / NumPy shape, not rows/cols assumptions |
| `int64` arrays silently truncated to `int32` | Become `CV_64S` if values don't fit (5.1) | Cast explicitly if a function needs `int32` |

Unchanged (safe): `imread/imwrite/imdecode/imencode`, `cvtColor`, `resize`, `GaussianBlur`,
`Canny`, `threshold`, `findContours` (returns `(contours, hierarchy)`), `morphologyEx`,
`findHomography`, `solvePnP`, `calibrateCamera`, `VideoCapture/VideoWriter`, `QRCodeDetector`,
`cv2.aruco.ArucoDetector`, `SIFT_create`, `ORB_create`, `BFMatcher`. Python calls stay
`cv2.<func>` even though C++ moved them to new modules (`geometry`, `calib`, `stereo`, `features`).

## Core conventions

- Images are NumPy arrays: `uint8`, shape `(H, W)` gray or `(H, W, 3)` **BGR** (not RGB).
  Convert before handing to Pillow/matplotlib/YOLO-from-array/ML models: `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.
- Sizes passed to OpenCV are `(width, height)`; NumPy `.shape` is `(height, width, channels)`.
- Points are `(x, y)`; NumPy indexing is `img[y, x]`. ROI crop: `img[y:y+h, x:x+w]` (a view — `.copy()` to detach).
- `cv2.imread` returns **`None`** on failure (no exception). Always check.
- Drawing functions modify in place; coordinates must be Python `int`s.
- Float images for processing: `img.astype(np.float32) / 255.0`; back with `np.clip(x*255,0,255).astype(np.uint8)`.

## Canonical snippets

### Read / write / convert / resize
```python
import cv2 as cv
import numpy as np

img = cv.imread("in.jpg", cv.IMREAD_COLOR)          # BGR uint8, or None
if img is None:
    raise FileNotFoundError("in.jpg")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
h, w = img.shape[:2]
small = cv.resize(img, (w // 2, h // 2), interpolation=cv.INTER_AREA)   # shrink: INTER_AREA
big = cv.resize(img, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)    # enlarge: CUBIC/LINEAR
cv.imwrite("out.png", small)
cv.imwrite("out.jpg", img, [cv.IMWRITE_JPEG_QUALITY, 90])
# From bytes (uploads, HTTP): 
arr = np.frombuffer(data_bytes, np.uint8); img = cv.imdecode(arr, cv.IMREAD_COLOR)
ok, buf = cv.imencode(".png", img)   # buf.tobytes()
```

### Blur, edges, thresholds, morphology
```python
blur = cv.GaussianBlur(gray, (5, 5), 0)
edges = cv.Canny(blur, 50, 150)
_, bw = cv.threshold(blur, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
adapt = cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2)
k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
clean = cv.morphologyEx(bw, cv.MORPH_OPEN, k)        # remove specks
clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)); eq = clahe.apply(gray)
```

### Contours → count / measure objects
```python
contours, hierarchy = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
objs = [c for c in contours if cv.contourArea(c) > 100]
for c in objs:
    x, y, w, h = cv.boundingRect(c)
    (cx, cy), r = cv.minEnclosingCircle(c)
    rect = cv.minAreaRect(c)                       # ((cx,cy),(w,h),angle)
    box = cv.boxPoints(rect).astype(np.int32)
    approx = cv.approxPolyDP(c, 0.02 * cv.arcLength(c, True), True)  # len(approx)==4 → quad
    cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
cv.drawContours(img, objs, -1, (0, 0, 255), 1)
n, labels, stats, centroids = cv.connectedComponentsWithStats(clean)  # stats: x,y,w,h,area
```

### Text (5.x)
```python
cv.putText(img, "count: 3", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)  # legacy, ASCII
font = cv.FontFace("sans")                       # built-in; or cv.FontFace("/path/font.ttf")
_ = cv.putText(img, "Señal — ¡ok!", (10, 60), (255, 255, 255), font, 24)  # (img,text,org,color,font,size_px[,weight,flags])
```

### Video file / webcam loop
```python
cap = cv.VideoCapture("video.mp4")               # or 0 for the default camera
if not cap.isOpened():
    raise RuntimeError("cannot open video")
fps = cap.get(cv.CAP_PROP_FPS); fps = fps if fps > 0 else 30
w, h = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
out = cv.VideoWriter("out.mp4", cv.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
while True:
    ok, frame = cap.read()
    if not ok:
        break
    out.write(frame)                              # frame size must equal (w, h), BGR uint8
cap.release(); out.release()
```
Webcams need a local machine (Claude Code on a Mac), not a cloud container.

### Face detection (YuNet — the main-wheel way)
```python
# Model: face_detection_yunet_2023mar.onnx from https://github.com/opencv/opencv_zoo
det = cv.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320), 0.9, 0.3, 5000)
det.setInputSize((img.shape[1], img.shape[0]))   # (w, h) of the actual image — required
_, faces = det.detect(img)                        # faces: None or (N, 15) float32
for f in (faces if faces is not None else []):
    x, y, w, h = map(int, f[:4]); score = f[14]  # f[4:14] = 5 landmarks (x,y)
    cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
```
Face recognition: `cv.FaceRecognizerSF.create(sface.onnx, "")` → `alignCrop`, `feature`, `match`.

### Features, matching, homography
```python
orb = cv.ORB_create(2000)                         # or cv.SIFT_create() (float descriptors)
k1, d1 = orb.detectAndCompute(g1, None); k2, d2 = orb.detectAndCompute(g2, None)
bf = cv.BFMatcher(cv.NORM_HAMMING)                # NORM_L2 for SIFT
good = [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
H, mask = cv.findHomography(src, dst, cv.RANSAC, 5.0)   # needs >= 4 matches
warped = cv.warpPerspective(img1, H, (img2.shape[1], img2.shape[0]))
```
Document scan: order 4 corners → `cv.getPerspectiveTransform(src4, dst4)` → `warpPerspective`.

### ONNX inference with `cv2.dnn`
```python
net = cv.dnn.readNetFromONNX("model.onnx")      # ENGINE_AUTO; ONNX + TFLite supported
blob = cv.dnn.blobFromImage(img, scalefactor=1/255.0, size=(640, 640), swapRB=True, crop=False)
net.setInput(blob)
out = net.forward()                               # keeps model output dtype in 5.1 (FP16 stays FP16)
# post-process; for boxes: idx = cv.dnn.NMSBoxes(boxes_xywh, scores, 0.25, 0.45)
```
YOLO models: export from Ultralytics with `format="onnx"` (see ultralytics skill). Default YOLO26/YOLO11
exports output `(1, nc+4, 8400)` and need NMS; YOLO26 exported with `nms=False` outputs `(1, 300, 6)`
boxes with no NMS needed. Details: `references/dnn.md`.

### QR / ArUco / tracking / motion
```python
data, pts, _ = cv.QRCodeDetector().detectAndDecode(img)
aruco = cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50), cv.aruco.DetectorParameters())
corners, ids, rejected = aruco.detectMarkers(gray)
tracker = cv.TrackerMIL.create(); tracker.init(frame, (x, y, w, h)); ok, box = tracker.update(next_frame)
mog = cv.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True); fg = mog.apply(frame)
```
Assigning detections to tracks: `cv.linearAssignment` (new in 5.1, Jonker-Volgenant).

## Workflow rules for Claude

1. Check environment first: `python -c "import cv2; print(cv2.__version__)"`. If missing,
   install the **headless** wheel in cloud/servers, the GUI wheel only on a desktop.
2. Never use an API from the gotchas table's left column without checking it exists.
3. Validate inputs (`imread` → `None`, `cap.isOpened()`), and save visual results to files.
4. When the user's request needs a pretrained model (faces, detection), name the exact
   model file and its official source (OpenCV Zoo on GitHub / Hugging Face `opencv/*`).
5. For "find every person/car" style detection, YOLO via the ultralytics skill is the
   better tool; use OpenCV for pre/post-processing, drawing and video I/O around it.

## References in this skill
- `references/migration-4-to-5.md` — full official 4→5 and 5.0→5.1 change list.
- `references/dnn.md` — DNN engine, blob preprocessing, YOLO/ONNX post-processing.
- `references/api-map.md` — task → function lookup table with key parameters.
- `references/sources.md` — URLs scraped and how to re-verify.
