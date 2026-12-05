# Task → cv2 function map (OpenCV 5.1 Python)

| Task | Function(s) | Notes |
|---|---|---|
| Read/write image | `imread(path, IMREAD_COLOR/GRAYSCALE/UNCHANGED)`, `imwrite`, `imdecode`, `imencode` | `imread` → `None` on failure; multi-page: `imreadmulti`, `imcount` |
| Color | `cvtColor(img, COLOR_BGR2RGB/GRAY/HSV/LAB/OKLAB)` | HSV H range is 0–179 for uint8 |
| Color mask | `inRange(hsv, lo, hi)` | red wraps around H=0/180: OR two ranges |
| Resize | `resize(img, (w,h), interpolation=INTER_AREA/LINEAR/CUBIC)` | |
| Rotate/flip | `rotate(img, ROTATE_90_CLOCKWISE)`, `flip(img, 1)`, `getRotationMatrix2D` + `warpAffine` | |
| Crop / pad | NumPy slice; `copyMakeBorder` | |
| Blur / denoise | `GaussianBlur`, `medianBlur`, `bilateralFilter`, `fastNlMeansDenoisingColored` | |
| Sharpen | `filter2D` with kernel `[[0,-1,0],[-1,5,-1],[0,-1,0]]`, or unsharp: `addWeighted(img,1.5,blur,-0.5,0)` | |
| Edges | `Canny`, `Sobel`, `Scharr`, `Laplacian` | blur first |
| Threshold | `threshold(..., THRESH_BINARY+THRESH_OTSU)`, `adaptiveThreshold` | input must be gray uint8 for Otsu |
| Morphology | `getStructuringElement`, `erode`, `dilate`, `morphologyEx(OPEN/CLOSE/GRADIENT/TOPHAT)` | |
| Contours | `findContours(bin, RETR_EXTERNAL/RETR_TREE, CHAIN_APPROX_SIMPLE)` → `(contours, hierarchy)` | white objects on black |
| Shape measures | `contourArea`, `arcLength`, `boundingRect`, `minAreaRect`+`boxPoints`, `minEnclosingCircle`, `fitEllipse`, `convexHull`, `approxPolyDP`, `moments` | centroid = m10/m00, m01/m00 |
| Blobs/labels | `connectedComponentsWithStats`, `SimpleBlobDetector_create` | |
| Lines/circles | `HoughLinesP`, `HoughCircles(gray, HOUGH_GRADIENT, dp, minDist, param1, param2, minRadius, maxRadius)` | |
| Segmentation | `watershed`, `grabCut`, `distanceTransform`, `kmeans` | |
| Histograms | `calcHist`, `equalizeHist`, `createCLAHE`, `compareHist` | |
| Template match | `matchTemplate(img, tpl, TM_CCOEFF_NORMED)` + `minMaxLoc` | |
| Features | `SIFT_create`, `ORB_create`, `FastFeatureDetector_create`, `ALIKED`, `DISK`, `XFeat`; `BFMatcher`, `FlannBasedMatcher`, `LightGlueMatcher`; `drawMatches` | AKAZE/BRISK/SURF → contrib |
| Geometry | `findHomography(RANSAC/USAC_MAGSAC)`, `getPerspectiveTransform`, `warpPerspective`, `estimateAffine2D` | |
| Panorama | `Stitcher_create(Stitcher_PANORAMA).stitch(imgs)` | |
| Calibration | `findChessboardCorners`, `cornerSubPix`, `calibrateCamera`, `undistort`, `getOptimalNewCameraMatrix`, `solvePnP`, `cv2.fisheye.*` | |
| Markers / codes | `aruco.ArucoDetector`, `aruco.CharucoDetector`, `QRCodeDetector`, `QRCodeDetectorAruco`, `barcode.BarcodeDetector` | |
| Faces | `FaceDetectorYN.create` (YuNet), `FaceRecognizerSF.create` (SFace) | Haar → contrib |
| Tracking | `TrackerMIL.create`, `TrackerNano.create(params)`, `TrackerVit.create(params)`, `TrackerDaSiamRPN.create` | Nano/Vit/DaSiamRPN need ONNX model files in params |
| Motion | `calcOpticalFlowPyrLK`, `calcOpticalFlowFarneback`, `DISOpticalFlow_create`, `createBackgroundSubtractorMOG2/KNN` | |
| Assignment | `linearAssignment` (5.1) | tracks↔detections |
| Inpaint | `inpaint(img, mask, 3, INPAINT_TELEA)` | or LaMa ONNX via dnn |
| Drawing | `line`, `rectangle`, `circle`, `ellipse`, `polylines`, `fillPoly`, `putText`, `FontFace`, `arrowedLine`, `drawMarker`, `alphaComposite` | |
| Video | `VideoCapture`, `VideoWriter(path, VideoWriter_fourcc(*"mp4v"), fps, (w,h))`, `CAP_PROP_*` | `get` → -1 unsupported |
| DNN | `dnn.readNetFromONNX`, `dnn.blobFromImage`, `dnn.NMSBoxes` | see dnn.md |
| GUI (desktop only) | `imshow`, `waitKey`, `namedWindow`, `createTrackbar`, `selectROI`, `destroyAllWindows` | not in headless wheels |
