# cv2.dnn in OpenCV 5.1 — practical reference

Sources: https://docs.opencv.org/5.x/ (index text), https://github.com/opencv/opencv/wiki/OpenCV-5.1,
https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration, and `help(cv2.dnn.*)` in the 5.1 wheel.

## Loading
```python
import cv2 as cv
net = cv.dnn.readNetFromONNX("model.onnx")                 # engine=cv.dnn.ENGINE_AUTO
net = cv.dnn.readNetFromONNX("model.onnx", cv.dnn.ENGINE_ORT)   # only if built WITH_ONNXRUNTIME
net = cv.dnn.readNetFromONNX(onnx_bytes)                    # from an in-memory buffer
net = cv.dnn.readNetFromTFLite("model.tflite")
net = cv.dnn.readNet("model.onnx")                          # dispatch by extension
```
Large models with external data: `readNetFromONNX(path, engine, mapExternalData=True)` memory-maps weights.
Pip wheels run on CPU. GPU needs a CUDA source build (5.1 new engine has a CUDA backend).

## Preprocessing
```python
blob = cv.dnn.blobFromImage(image, scalefactor=1/255.0, size=(W, H), mean=(0,0,0),
                            swapRB=True, crop=False, ddepth=cv.CV_32F)   # -> (1, 3, H, W)
blobs = cv.dnn.blobFromImages([img1, img2], 1/255.0, (W, H), swapRB=True)
```
`swapRB=True` converts OpenCV's BGR to the RGB most models expect. ImageNet-style
normalization (mean/std) must be done manually if std != 1: build float image, subtract mean,
divide std, then `blobFromImage(x, 1.0, size)`.

Letterbox (keep aspect) for YOLO-style models:
```python
def letterbox(img, new=640, color=(114,114,114)):
    h, w = img.shape[:2]; r = min(new / h, new / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv.resize(img, (nw, nh), interpolation=cv.INTER_LINEAR)
    top, left = (new - nh) // 2, (new - nw) // 2
    out = cv.copyMakeBorder(resized, top, new - nh - top, left, new - nw - left, cv.BORDER_CONSTANT, value=color)
    return out, r, (left, top)
```

## Running
```python
net.setInput(blob)                         # or net.setInput(blob, "input_name")
out = net.forward()                        # single output
outs = net.forward(net.getUnconnectedOutLayersNames())   # all outputs
```

## Post-processing YOLO ONNX exports (Ultralytics)
- **YOLOv8/YOLO11 detect** export: output `(1, 4+nc, N)` → transpose to `(N, 4+nc)`; columns `cx, cy, w, h, class scores...`; needs NMS:
```python
p = out[0].T
scores = p[:, 4:].max(1); cls = p[:, 4:].argmax(1); keep = scores > 0.25
b = p[keep, :4]; boxes = np.c_[b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,2], b[:,3]]   # x,y,w,h
idx = cv.dnn.NMSBoxes(boxes.tolist(), scores[keep].tolist(), 0.25, 0.45)
# undo letterbox: x = (x - left) / r, y = (y - top) / r
```
- **YOLO26** has a dual head. Default `model.export(format="onnx")` uses the one-to-many head: output
  `(1, nc+4, 8400)`, same post-processing (with NMS) as above. `model.export(format="onnx", nms=False)` uses the
  NMS-free one-to-one head: output `(1, 300, 6)` = `x1, y1, x2, y2, score, class` in letterboxed input pixels —
  just threshold on score and undo the letterbox (source: https://docs.ultralytics.com/models/yolo26). Always print `out.shape` first and adapt.

## Inspecting a model
`net.getLayerNames()`, `net.getUnconnectedOutLayersNames()`. If a model fails to load, report the
operator from the error, check ONNX opset, and fall back to ONNX Runtime (`onnxruntime` pip) if needed.

## High-level wrappers (still in 5.1)
`cv.dnn_DetectionModel`, `cv.dnn_ClassificationModel`, `cv.dnn_SegmentationModel`,
`cv.dnn_TextDetectionModel_DB`, `cv.dnn_TextRecognitionModel` wrap preprocessing (`setInputParams`).
They return float even for FP16 models.

## Model sources
OpenCV Zoo: https://github.com/opencv/opencv_zoo (YuNet face, SFace, PP-OCR, MediaPipe palm/pose ONNX, etc.)
and Hugging Face org `opencv`.
