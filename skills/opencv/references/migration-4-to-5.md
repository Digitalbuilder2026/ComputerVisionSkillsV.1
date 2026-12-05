# OpenCV 4.x → 5.x migration (official, condensed)

Source: https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration (rev. Jun 2026) and
https://github.com/opencv/opencv/wiki/OpenCV-5.1 (Nov 2026). Python items were verified
by introspecting the `opencv-python-headless==5.1.0.95` and `opencv-contrib-python-headless==5.1.0.95` wheels.

## Build / language
- C++17 minimum (GCC 8, Clang 9, MSVC 19.14). Python 2 dropped; Python 3.6+.
- Legacy C API (`CvMat`, `IplImage`, `cvCreateMat`, ...) fully removed. `CV_8U`, `CV_32F` macros remain.
- License: Apache 2.

## Module restructuring (C++ headers / Java packages change; **Python names do not**)
| Functionality | 4.x | 5.x |
|---|---|---|
| calibrateCamera, stereoCalibrate | calib3d | `calib` |
| StereoBM, StereoSGBM, reprojectImageTo3D | calib3d | `stereo` |
| findHomography, solvePnP, estimateAffine*, triangulatePoints | calib3d | `geometry` |
| convexHull, convexityDefects, minAreaRect, minEnclosingCircle, fitEllipse, Subdiv2D | imgproc | `geometry` |
| TSDF, odometry, point-cloud I/O | contrib/rgbd | `ptcloud` |
| features2d | features2d | `features` (`#include <opencv2/features.hpp>`) |
| SURF, BRIEF, FREAK, LUCID, DAISY, (AKAZE, KAZE, BRISK in the wheel) | features2d/xfeatures2d | contrib `xfeatures2d` |
| `ml` (SVM, RTrees, KNearest...) and `gapi` | main | contrib |
| CascadeClassifier (Haar), HOGDescriptor | objdetect | contrib `xobjdetect` |
`opencv2/calib3d.hpp` still exists in C++ and includes geometry+calib+stereo.

Python wheel check (5.1.0): main wheel lacks `CascadeClassifier`, `HOGDescriptor`, `ml`,
`AKAZE_create`, `KAZE_create`, `BRISK_create`, `TrackerKCF_create`, `TrackerCSRT_create`.
Contrib wheel has `CascadeClassifier`, `HOGDescriptor`, `ml`, `TrackerKCF/CSRT`, `ximgproc`,
`face`, `legacy`, and `cv2.xfeatures2d.AKAZE_create/KAZE_create/BRISK_create/SURF_create`;
Haar XML files are in `cv2.data.haarcascades` (contrib wheel).

## Core
- `Mat` can be 0-D and 1-D. `std::vector`/1-D NumPy → true 1-D Mat (was Nx1). Use `total()`.
- `MatShape` replaces `MatSize` (alias kept).
- New depths: `CV_16BF`, `CV_32U`, `CV_64U`, `CV_64S`, `CV_Bool` (5.0); FP8 `CV_8F_E4M3FN`, `CV_8F_E4M3FNUZ` (5.1). `CV_Bool` usable as masks.
- 5.1: NumPy-style broadcasting for arithmetic/comparison/math; `cv.texpr("clamp({0} - {1}, 0, 10)", [a, b])` fused expressions; N-D `concat/split/slice/repeat/reshape/transpose/squeeze/unsqueeze/flatten`; `transposeND` deprecated; `Mat_ <<` comma init removed.
- 5.1: `cvRound/saturate_cast` saturate consistently on all CPUs.
- 5.1 Python: int64 arrays → `CV_32S` only if all values fit, else `CV_64S`; zero-length dims return empty arrays, not `None`; `cv.setUseExactNumpyDtypes(True)` (+ `import ml_dtypes`) keeps bfloat16/float8 dtypes.
- 5.1: `bitwise_not` on `CV_Bool` is a logical not.

## DNN
- New graph engine (dynamic shapes, If/Loop, QDQ, attention fusion). ONNX coverage 170/205 ops (83.67%, ONNX backend scoreboard, 5.1).
- 5.0 had ENGINE_CLASSIC/NEW/AUTO/ORT. **5.1 removed the classic engine**: `ENGINE_AUTO` (0, default), `ENGINE_OPENCV` (1), `ENGINE_ORT` (2; needs build with `WITH_ONNXRUNTIME=ON`). Env var `OPENCV_FORCE_DNN_ENGINE`: 1 = OpenCV, 2 = ORT.
- Removed loaders: `readNetFromCaffe`, `readNetFromDarknet` (5.0), `readNetFromTensorflow` (5.1). Remaining in Python: `readNet`, `readNetFromONNX`, `readNetFromTFLite`, `readNetFromModelOptimizer`.
- 5.1: CUDA backend for the new engine (source builds with CUDA; pip wheels are CPU).
- 5.1: `Net::forward()` keeps model output dtype (FP16/BF16 out stays FP16/BF16); high-level `Model` classes still return float.
- 5.1: `blobFromImage(s)` and `Image2BlobParams` accept `interpolation` (`INTER_LINEAR_EXACT` for bit-exact).
- LLM/VLM: built-in tokenizer (`cv::dnn::Tokenizer`, BPE/WordPiece/Unigram), KV cache (`Net::reserveKVCache()`), `MatMulNBits` quantized models.

## Imgproc
- `INTER_NEAREST` == `INTER_NEAREST_EXACT`, matches Pillow.
- `warpAffine/warpPerspective/remap` bilinear/bicubic more exact → outputs differ slightly from 4.x.
- Text: TrueType engine (STB, HarfBuzz shaping in 5.1). `cv.FontFace("sans")` / custom `.ttf`; new `putText(img, text, org, color, fface, size[, weight[, flags[, wrap]]]) -> (retval, img)` and `PUT_TEXT_ALIGN_LEFT/CENTER/RIGHT`, `PUT_TEXT_ORIGIN_TL/BL`, `PUT_TEXT_WRAP`. Hershey constants still work but render with Rubik. 5.1: only Rubik built in by default (CJK/italic optional or loaded at runtime via `FontFace.setBuiltinFont`).
- 5.1: `cv.alphaComposite` (Porter-Duff), Oklab color space (`COLOR_BGR2OKLAB`, `COLOR_OKLAB2BGR`, ...).

## Features
- 5.0: learned `ALIKED`, `DISK`, `LightGlueMatcher` (+ stitching `LightGlueFeaturesMatcher`). 5.1: `XFeat`; LightGlue with DISK (`LG_DISK`); SIFT on OpenCL via `UMat`.
- Classic SIFT, ORB, FAST, GFTT, MSER, SimpleBlobDetector remain in main.

## Video I/O
- `VideoCapture.get()` returns **-1** for unsupported properties (was 0). Check `< 0`.
- 5.1: `cv::videoio_registry::enumerateDevices()` camera enumeration; VideoWriter encoder controls (bitrate, CRF, preset, GOP, pixel format) with FFmpeg/GStreamer; 16-bit AVIF.

## Calibration / 3D
- `calibrateMultiview`, `registerCameras`; hand-eye from Python (5.1); `float64` points accepted (5.1).
- 5.1: `CALIB_DISABLE_SCHUR_COMPLEMENT` value changed; fisheye numeric flags from 4.x rejected.
- 5.1 new: `cv::linearAssignment`, `cv::viz3d`, 3D Gaussian splats, `cv::slam::VisualOdometry`, point-cloud outlier removal / Ball-Pivoting.
