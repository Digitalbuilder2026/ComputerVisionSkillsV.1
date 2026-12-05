"""Run the OpenCV 5.x SKILL.md snippets on synthetic images (opencv-python-headless 5.1).
pytest tests/test_opencv.py   (the dnn test also needs ultralytics + onnx; it is skipped otherwise)"""
import numpy as np
import pytest

cv = pytest.importorskip("cv2")


@pytest.fixture
def img():
    im = np.full((240, 320, 3), 255, np.uint8)
    cv.circle(im, (60, 60), 30, (0, 0, 0), -1)
    cv.rectangle(im, (150, 40), (230, 120), (0, 0, 0), -1)
    cv.circle(im, (250, 180), 25, (0, 0, 0), -1)
    return im


def test_version_and_5x_api():
    assert int(cv.__version__.split(".")[0]) >= 5
    for name in ("FontFace", "linearAssignment", "FaceDetectorYN", "QRCodeDetector"):
        assert hasattr(cv, name), name
    assert not hasattr(cv, "CascadeClassifier")  # moved to contrib in 5.x
    assert hasattr(cv.dnn, "ENGINE_AUTO")


def test_io_resize_bytes(img, tmp_path):
    h, w = img.shape[:2]
    small = cv.resize(img, (w // 2, h // 2), interpolation=cv.INTER_AREA)
    assert small.shape[:2] == (120, 160)
    assert cv.imwrite(str(tmp_path / "o.jpg"), img, [cv.IMWRITE_JPEG_QUALITY, 90])
    assert cv.imread(str(tmp_path / "missing.jpg")) is None
    ok, buf = cv.imencode(".png", img)
    back = cv.imdecode(np.frombuffer(buf.tobytes(), np.uint8), cv.IMREAD_COLOR)
    assert np.array_equal(back, img)


def test_threshold_contours_count(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    cv.Canny(blur, 50, 150)
    _, bw = cv.threshold(blur, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2)
    clean = cv.morphologyEx(bw, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    contours, _ = cv.findContours(clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    objs = [c for c in contours if cv.contourArea(c) > 100]
    assert len(objs) == 3
    quads = [c for c in objs if len(cv.approxPolyDP(c, 0.02 * cv.arcLength(c, True), True)) == 4]
    assert len(quads) == 1
    cv.boxPoints(cv.minAreaRect(objs[0])).astype(np.int32)
    n, labels, stats, centroids = cv.connectedComponentsWithStats(clean)
    assert n == 4  # background + 3


def test_text_5x(img):
    cv.putText(img, "count: 3", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    font = cv.FontFace("sans")
    before = img.copy()
    cv.putText(img, "Señal — ¡ok!", (10, 200), (255, 0, 0), font, 24)
    assert not np.array_equal(before, img)


def test_video_roundtrip(img, tmp_path):
    p = str(tmp_path / "v.mp4")
    out = cv.VideoWriter(p, cv.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(5):
        out.write(img)
    out.release()
    cap = cv.VideoCapture(p)
    assert cap.isOpened()
    frames = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        frames += 1
    cap.release()
    assert frames == 5


def test_features_homography(img):
    g1 = cv.cvtColor(cv.GaussianBlur(np.random.default_rng(0).integers(0, 255, (240, 320, 3), np.uint8), (3, 3), 0), cv.COLOR_BGR2GRAY)
    M = np.float32([[1, 0, 10], [0, 1, 5]])
    g2 = cv.warpAffine(g1, M, (320, 240))
    orb = cv.ORB_create(2000)
    k1, d1 = orb.detectAndCompute(g1, None); k2, d2 = orb.detectAndCompute(g2, None)
    good = [m for m, n in cv.BFMatcher(cv.NORM_HAMMING).knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, _ = cv.findHomography(src, dst, cv.RANSAC, 5.0)
    assert np.allclose(H[:2, 2], (10, 5), atol=1.5)


def test_qr_aruco_tracking(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    cv.QRCodeDetector().detectAndDecode(img)
    aruco = cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50), cv.aruco.DetectorParameters())
    aruco.detectMarkers(gray)
    t = cv.TrackerMIL.create(); t.init(img, (150, 40, 80, 80)); t.update(img)
    cv.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True).apply(img)


def test_linear_assignment():
    cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]], np.float32)
    res = cv.linearAssignment(cost)
    assert res is not None
