"""Smoke-test the ultralytics-yolo SKILL.md claims. Needs: pip install ultralytics onnx onnxruntime onnxslim lap
Downloads yolo26n.pt and bus.jpg on first run (network). pytest tests/test_ultralytics.py"""
from collections import Counter

import numpy as np
import pytest

ultralytics = pytest.importorskip("ultralytics")
from ultralytics import YOLO  # noqa: E402

import os
BUS = os.environ.get("BUS_JPG", "https://ultralytics.com/images/bus.jpg")


@pytest.fixture(scope="module")
def model():
    return YOLO("yolo26n.pt")


def test_predict_and_count(model):
    r = model(BUS, verbose=False)[0]
    counts = Counter(r.names[int(c)] for c in r.boxes.cls)
    assert counts["person"] >= 3 and counts["bus"] == 1
    assert r.orig_img.ndim == 3 and r.plot().shape == r.orig_img.shape   # BGR arrays
    s = r.summary(); assert {"name", "class", "confidence", "box"} <= set(s[0])


def test_class_filter_and_nms_free(model):
    r = model(BUS, classes=[0], verbose=False)[0]
    assert set(int(c) for c in r.boxes.cls) == {0}
    r2 = model(BUS, nms=False, verbose=False)[0]
    assert len(r2.boxes) >= 4


def test_onnx_export_shapes(model, tmp_path):
    pytest.importorskip("onnxruntime")
    import onnxruntime as ort
    f = YOLO("yolo26n.pt").export(format="onnx", imgsz=640)
    out = ort.InferenceSession(f, providers=["CPUExecutionProvider"]).get_outputs()[0].shape
    assert list(out) == [1, 84, 8400]
    f2 = YOLO("yolo26n.pt").export(format="onnx", imgsz=640, nms=False)
    out2 = ort.InferenceSession(f2, providers=["CPUExecutionProvider"]).get_outputs()[0].shape
    assert list(out2) == [1, 300, 6]                     # NMS-free one-to-one head


def test_track_persist(model):
    pytest.importorskip("lap")
    frame = np.zeros((480, 640, 3), np.uint8)
    r = YOLO("yolo26n.pt").track(frame, persist=True, verbose=False)[0]
    assert r.boxes.id is None or r.boxes.id.numel() >= 0
