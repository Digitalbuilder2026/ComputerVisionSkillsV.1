# Sources (scraped with Firecrawl, 2026-12-05)

Ultralytics serves Markdown copies of each docs page by appending `.md`; those were scraped.

- Docs home: https://docs.ultralytics.com/
- Models overview: https://docs.ultralytics.com/models
- YOLO26: https://docs.ultralytics.com/models/yolo26
- Predict mode: https://docs.ultralytics.com/modes/predict
- Track mode: https://docs.ultralytics.com/modes/track
- Train mode: https://docs.ultralytics.com/modes/train
- Export mode: https://docs.ultralytics.com/modes/export
- Detection dataset format: https://docs.ultralytics.com/datasets/detect
- Object counting solution: https://docs.ultralytics.com/guides/object-counting
- End-to-end detection guide: https://docs.ultralytics.com/guides/end2end-detection
- PyPI: https://pypi.org/project/ultralytics/ (8.4.227 at time of writing)

## Verification log (ultralytics 8.4.227, torch 2.15.0+cpu, Python 3.13)
- `YOLO("yolo26n.pt")` auto-downloaded; bus.jpg → 5 boxes (bus + 4 persons); `summary()`, `to_json`, `to_csv`, `numpy()` present.
- `nms=False` predict works; `classes=[0], conf=0.4` → 4 persons.
- `-seg`, `-cls`, `-pose` weights load; masks `(N,H,W)`, `masks.xy` polygons, `probs.top1/top1conf/top5`, keypoints `(N,17,2)`.
- ONNX export: default → `(1, 84, 8400)`; `nms=False` → `(1, 300, 6)`; both load in OpenCV 5.1 `cv2.dnn`; `YOLO("x.onnx")` predicts via ONNX Runtime.
- Export needed `onnx`, `onnxruntime`, `onnxslim` installed manually (AutoUpdate skipped offline). Tracking needed `lap`; solutions needed `shapely`.
- `model.track(frame, persist=True)` → stable IDs `[1,2,3,4]` across frames.
- `solutions.ObjectCounter(...)(frame)` → `SolutionResults` with `plot_im, in_count, out_count, classwise_count, total_tracks`.
- `train(data="coco8.yaml", epochs=1, imgsz=160, device="cpu")` completed; `val()` returned `box.map50`.
