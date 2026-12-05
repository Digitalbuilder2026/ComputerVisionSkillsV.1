# OpenCV.js 5.x cheatsheet

Sources: https://docs.opencv.org/5.x/js_tutorials/js_core/js_basic_ops/js_basic_ops.html,
https://docs.opencv.org/5.x/js_tutorials/js_setup/js_usage/js_usage.html,
https://raw.githubusercontent.com/opencv/opencv/5.x/platforms/js/opencv_js.config.py

## Mat
| Need | Code |
|---|---|
| Properties | `mat.rows`, `mat.cols`, `mat.size()` → `{width,height}`, `mat.type()`, `mat.depth()`, `mat.channels()`, `mat.isContinuous()` |
| Construct | `new cv.Mat()`, `new cv.Mat(rows, cols, type)`, `new cv.Mat(rows, cols, type, new cv.Scalar(...))`, `new cv.Mat(size, type)` |
| Static | `cv.Mat.zeros(r,c,t)`, `cv.Mat.ones(r,c,t)`, `cv.Mat.eye(r,c,t)` |
| Factories | `cv.matFromArray(r, c, cv.CV_32FC1, [..])`, `cv.matFromImageData(ctx.getImageData(...))` |
| Copy | `mat.clone()`, `src.copyTo(dst, mask)` |
| Type convert | `src.convertTo(dst, cv.CV_32F, alpha=1, beta=0)` |
| ROI | `const r = src.roi(new cv.Rect(x,y,w,h)); ... r.delete();` |
| Channels | `const v = new cv.MatVector(); cv.split(src, v); const R = v.get(0); cv.merge(v, dst);` |
| Pixel read | `mat.data[(row*mat.cols + col)*mat.channels() + ch]`; `mat.ucharPtr(row, col)` → `[R,G,B,A]`; `mat.ucharAt(row, col*ch)`; float: `floatPtr`, `data32F` |
| Typed arrays | `data`→CV_8U, `data8S`, `data16U`, `data16S`, `data32S`, `data32F`, `data64F` |
| Free | `mat.delete()` (also MatVector, objects from `.get()`, detectors, nets) |

Types: `cv.CV_8UC1/3/4`, `cv.CV_32FC1`, `cv.CV_32SC2`, etc. `src.type()` mismatches cause most errors.

## Canvas / DOM I/O
- `cv.imread(imgElementOrCanvasOrId)` → RGBA `CV_8UC4`.
- `cv.imshow(canvasOrId, mat)` — 8-bit 1/3/4 channels.
- `new cv.VideoCapture(videoElement).read(matRGBA)` — uses the video element's `width`/`height` attributes.
- Node.js: no DOM. Decode with `jimp` (`cv.matFromImageData(jimpImg.bitmap)`) or emulate with `jsdom` + `canvas` (official Node tutorial).

## Common call signatures (output args are passed in)
```js
cv.cvtColor(src, dst, cv.COLOR_RGBA2GRAY);           // RGBA2RGB, RGBA2BGR, RGB2HSV, GRAY2RGBA ...
cv.resize(src, dst, new cv.Size(w, h), 0, 0, cv.INTER_AREA);
cv.GaussianBlur(src, dst, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);
cv.medianBlur(src, dst, 5);
cv.bilateralFilter(src3ch, dst, 9, 75, 75, cv.BORDER_DEFAULT);
cv.Canny(gray, edges, 50, 150, 3, false);
cv.threshold(gray, dst, 127, 255, cv.THRESH_BINARY);  // + cv.THRESH_OTSU
cv.adaptiveThreshold(gray, dst, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2);
const k = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5));
cv.morphologyEx(src, dst, cv.MORPH_OPEN, k); k.delete();
cv.inRange(hsv, lowMat, highMat, mask);              // low/high are Mats same size/type, or cv.Mat from Scalar
cv.findContours(bin, contours /*MatVector*/, hierarchy /*Mat*/, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
cv.drawContours(dst, contours, -1, new cv.Scalar(255, 0, 0, 255), 2);
cv.HoughLinesP(edges, lines, 1, Math.PI / 180, 50, 50, 10);   // lines.data32S: x1,y1,x2,y2 per row
cv.HoughCircles(gray, circles, cv.HOUGH_GRADIENT, 1, 45, 75, 40, 0, 0); // circles.data32F: x,y,r
const M = cv.getPerspectiveTransform(srcPts4 /*matFromArray(4,1,CV_32FC2,[...])*/, dstPts4);
cv.warpPerspective(src, dst, M, new cv.Size(w, h));
cv.matchTemplate(src, tpl, result, cv.TM_CCOEFF_NORMED); const mm = cv.minMaxLoc(result); // mm.maxLoc
cv.putText(img, "text", new cv.Point(10, 30), cv.FONT_HERSHEY_SIMPLEX, 1.0, new cv.Scalar(255,255,255,255), 2);
```

## Features / matching
```js
const orb = new cv.ORB(1000), kp1 = new cv.KeyPointVector(), des1 = new cv.Mat(), none = new cv.Mat();
orb.detectAndCompute(gray1, none, kp1, des1);
const bf = new cv.BFMatcher(cv.NORM_HAMMING, true), matches = new cv.DMatchVector();
bf.match(des1, des2, matches);
// matches.get(i).queryIdx / trainIdx / distance;  kp1.get(i).pt.x
// delete orb, kp*, des*, none, bf, matches
```

## QR / ArUco
```js
const qr = new cv.QRCodeDetector(), pts = new cv.Mat();
const text = qr.detectAndDecode(src, pts);          // "" if none
const dict = cv.getPredefinedDictionary(cv.DICT_4X4_50);
const det = new cv.aruco_ArucoDetector(dict, new cv.aruco_DetectorParameters(), new cv.aruco_RefineParameters(10, 3, true));
const corners = new cv.MatVector(), ids = new cv.Mat(), rejected = new cv.MatVector();
det.detectMarkers(gray, corners, ids, rejected);
```
(Binding names follow `opencv_js.config.py`: `aruco_ArucoDetector`, `aruco_DetectorParameters`, `aruco_RefineParameters`;
if a call fails, check `Object.keys(cv).filter(k => /aruco/i.test(k))` in the browser console.)

## Motion
```js
const mog = new cv.BackgroundSubtractorMOG2(500, 16, true); mog.apply(frame, fgmask);
cv.calcOpticalFlowPyrLK(prevGray, gray, p0, p1, st, err, new cv.Size(15, 15), 2, criteria);
cv.CamShift(probImage, trackWindow /*cv.Rect*/, termCrit);  // returns [rotatedRect, window]
```

## Full 5.x binding whitelist (opencv_js.config.py)
- core: absdiff add addWeighted bitwise_and/not/or/xor cartToPolar compare convertScaleAbs copyMakeBorder countNonZero determinant dft divide divSpectrums eigen exp flip getOptimalDFTSize gemm hconcat inRange invert kmeans log magnitude max mean meanStdDev merge min minMaxLoc mixChannels multiply norm normalize perspectiveTransform polarToCart pow randn randu reduce repeat rotate setIdentity setRNGSeed solve solvePoly split sqrt subtract trace transform transpose vconcat setLogLevel getLogLevel LUT
- imgproc: adaptiveThreshold applyColorMap approxPolyDP approxPolyN arcLength arrowedLine bilateralFilter blendLinear blur boundingRect boxFilter calcBackProject calcHist Canny circle clipLine compareHist connectedComponents connectedComponentsWithStats contourArea convertMaps convexHull convexityDefects cornerHarris cornerMinEigenVal createCLAHE createHanningWindow createLineSegmentDetector cvtColor demosaicing dilate distanceTransform distanceTransformWithLabels drawContours drawMarker ellipse ellipse2Poly equalizeHist erode fillConvexPoly fillPoly filter2D findContours findContoursLinkRuns fitEllipse fitEllipseAMS fitEllipseDirect fitLine floodFill GaussianBlur getAffineTransform getFontScaleFromHeight getPerspectiveTransform getRectSubPix getRotationMatrix2D getStructuringElement goodFeaturesToTrack grabCut HoughLines HoughLinesP HoughCircles HuMoments integral integral2 intersectConvexConvex invertAffineTransform isContourConvex Laplacian line matchShapes matchTemplate medianBlur minAreaRect minEnclosingCircle minEnclosingTriangle moments morphologyEx pointPolygonTest polylines preCornerDetect putText pyrDown pyrUp rectangle remap resize rotatedRectangleIntersection Scharr sepFilter2D Sobel spatialGradient sqrBoxFilter stackBlur threshold warpAffine warpPerspective warpPolar watershed; CLAHE; segmentation_IntelligentScissorsMB
- objdetect: getPredefinedDictionary extendDictionary drawDetectedMarkers generateImageMarker drawDetectedCornersCharuco drawDetectedDiamonds; QRCodeDetector; QRCodeDetectorAruco; barcode_BarcodeDetector; aruco_Dictionary/Board/GridBoard/CharucoBoard/CharucoParameters/DetectorParameters/RefineParameters/ArucoDetector/CharucoDetector; mcc_CCheckerDetector; FaceDetectorYN
- video: CamShift calcOpticalFlowFarneback calcOpticalFlowPyrLK createBackgroundSubtractorMOG2 findTransformECC meanShift; BackgroundSubtractorMOG2; TrackerMIL
- dnn: readNetFromONNX readNetFromTFLite readNet blobFromImage; dnn_Net.setInput/forward/setPreferableBackend/getUnconnectedOutLayersNames
- features: Feature2D (detect compute detectAndCompute) ORB MSER FastFeatureDetector GFTTDetector SimpleBlobDetector DescriptorMatcher BFMatcher drawKeypoints drawMatches drawMatchesKnn
- photo: inpaint, createAlignMTB, createCalibrateDebevec/Robertson, createMergeDebevec/Mertens/Robertson, createTonemapDrago/Mantiuk/Reinhard
- 3d: findHomography calibrateCameraExtended drawFrameAxes estimateAffine2D getDefaultNewCameraMatrix initUndistortRectifyMap Rodrigues solvePnP solvePnPRansac solvePnPRefineLM projectPoints undistort
- calib: fisheye_initUndistortRectifyMap fisheye_projectPoints; UsacParams
