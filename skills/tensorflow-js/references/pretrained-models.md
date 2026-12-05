# TF.js pretrained vision models (`@tensorflow-models/*`)

Condensed from each package README in https://github.com/tensorflow/tfjs-models (master, fetched
2026-12-05). Versions are npm latest on that date. All inputs accept `HTMLImageElement`,
`HTMLVideoElement`, `HTMLCanvasElement`, `ImageData` or `tf.Tensor3D`; output coordinates are in
input-image pixels unless noted.

Script-tag pattern: load `@tensorflow/tfjs@4.22.0` (or `tfjs-core` + `tfjs-converter` + a backend),
then the model bundle, e.g. `https://cdn.jsdelivr.net/npm/@tensorflow-models/pose-detection@2.1.3`.
Global names: `cocoSsd`, `mobilenet`, `faceDetection`, `faceLandmarksDetection`, `poseDetection`,
`handPoseDetection`, `bodySegmentation`, `deeplab`, `depthEstimation`, `knnClassifier`.

## coco-ssd 2.2.3: object detection (80 COCO classes)
```js
const model = await cocoSsd.load({ base: "lite_mobilenet_v2", modelUrl: undefined });
// base: "lite_mobilenet_v2" (default, smallest/fastest) | "mobilenet_v2" (most accurate) | "mobilenet_v1"
const preds = await model.detect(img, maxNumBoxes = 20, minScore = 0.5);
// [{ bbox: [x, y, width, height], class: "person", score: 0.83 }]
```
Weights: `storage.googleapis.com/tfjs-models/savedmodel/ssdlite_mobilenet_v2/model.json` (and
`ssd_mobilenet_v2`, `ssd_mobilenet_v1`). NMS is single-class and runs on CPU. In the verified
starter, the lite model found 2 of the 4 people in Ultralytics' bus.jpg at minScore 0.5. Use
`mobilenet_v2` or a lower `minScore` when recall matters, or a converted YOLO (`assets/yolo-tfjs.js`).

## mobilenet 2.1.1: ImageNet classification and embeddings
```js
const net = await mobilenet.load({ version: 2, alpha: 1.0, modelUrl, inputRange: [0, 1] });
// version 1 | 2; alpha 0.25 (v1 only) | 0.5 | 0.75 | 1.0
await net.classify(img, topk = 3);      // [{ className: "Egyptian cat", probability: 0.83 }]
net.infer(img, embedding = true);       // tf.Tensor embedding (false = 1000 unnormalized logits); dispose it
```
Default URLs are tfhub.dev `google/imagenet/mobilenet_v{1,2}_*_224/classification/*`.

## face-detection 1.0.3: MediaPipe face detector (6 keypoints)
```js
const detector = await faceDetection.createDetector(faceDetection.SupportedModels.MediaPipeFaceDetector,
  { runtime: "tfjs", maxFaces: 1, modelType: "short", detectorModelUrl });   // "short" ≤2 m, "full" ≤5 m
const faces = await detector.estimateFaces(img, { flipHorizontal: false });
// [{ box: { xMin, xMax, yMin, yMax, width, height }, keypoints: [{ x, y, name }] }]
// names: rightEye, leftEye, noseTip, mouthCenter, rightEarTragion, leftEarTragion
```
`runtime: "mediapipe"` uses `@mediapipe/face_detection` with `solutionPath`.
Set `maxFaces` to the real maximum, because extra slots cost time.

## face-landmarks-detection 1.0.6: face mesh
```js
const detector = await faceLandmarksDetection.createDetector(
  faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
  { runtime: "tfjs", maxFaces: 1, refineLandmarks: true });   // refine: iris + finer eyes/lips → 478 points
const faces = await detector.estimateFaces(img, { flipHorizontal: false });
// [{ box, keypoints: [{ x, y, z, name? }] }]
```

## pose-detection 2.1.3: MoveNet, BlazePose, PoseNet
```js
const detector = await poseDetection.createDetector(poseDetection.SupportedModels.MoveNet, {
  modelType: poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,  // | SINGLEPOSE_THUNDER | MULTIPOSE_LIGHTNING (≤6 people)
  enableSmoothing: true,              // temporal filter (uses video.currentTime or a timestamp arg)
  minPoseScore: 0.25,                 // multipose
  multiPoseMaxDimension: 256,         // multiple of 32; 128–512
  enableTracking: true, trackerType: poseDetection.TrackerType.BoundingBox,   // multipose IDs
  modelUrl });
const poses = await detector.estimatePoses(video, { flipHorizontal: false }, timestampMs);
// [{ score, keypoints: [{ x, y, score, name }], box?, id? }]
poseDetection.calculators.keypointsToNormalizedKeypoints(pose.keypoints, { height, width });
```
BlazePose: `createDetector(SupportedModels.BlazePose, { runtime: "tfjs", modelType: "lite"|"full"|"heavy", enableSegmentation })`
returns 33 keypoints, plus `keypoints3D` (meters, hip-centered) and `segmentation.mask`.
Only PoseNet and MULTIPOSE MoveNet detect several people.

COCO 17 keypoints (MoveNet, PoseNet):
0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear, 5 left_shoulder, 6 right_shoulder,
7 left_elbow, 8 right_elbow, 9 left_wrist, 10 right_wrist, 11 left_hip, 12 right_hip,
13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle.
Skeleton pairs: `poseDetection.util.getAdjacentPairs(poseDetection.SupportedModels.MoveNet)`.

BlazePose 33: 0 nose, 1–3 left eye inner/eye/outer, 4–6 right eye inner/eye/outer, 7 left_ear,
8 right_ear, 9 mouth_left, 10 mouth_right, 11/12 shoulders, 13/14 elbows, 15/16 wrists,
17/18 pinky, 19/20 index, 21/22 thumb, 23/24 hips, 25/26 knees, 27/28 ankles, 29/30 heels,
31/32 foot_index (odd = left, even = right).

Scores aren't calibrated across models. Pick a threshold per app (≈0.3 is a common start).

## hand-pose-detection 2.0.1: MediaPipe Hands (21 keypoints)
```js
const detector = await handPoseDetection.createDetector(handPoseDetection.SupportedModels.MediaPipeHands,
  { runtime: "tfjs", modelType: "full", maxHands: 2 });       // "lite" | "full"
const hands = await detector.estimateHands(video, { flipHorizontal: false });
// [{ handedness: "Left"|"Right", score, keypoints: [{ x, y, name }], keypoints3D: [{ x, y, z, name }] }]
```
0 wrist; thumb 1 cmc, 2 mcp, 3 ip, 4 tip; index 5 mcp, 6 pip, 7 dip, 8 tip; middle 9–12;
ring 13–16; pinky 17–20 (mcp, pip, dip, tip). Handedness assumes a mirrored (selfie) image.

## body-segmentation 1.0.2: person masks
```js
const segmenter = await bodySegmentation.createSegmenter(
  bodySegmentation.SupportedModels.MediaPipeSelfieSegmentation, { runtime: "tfjs", modelType: "general" });
const people = await segmenter.segmentPeople(video);
const mask = await bodySegmentation.toBinaryMask(people);              // ImageData
await bodySegmentation.drawMask(canvas, video, mask, 0.7, 3);          // opacity, blur
await bodySegmentation.drawBokehEffect(canvas, video, people, 0.5, 3); // background blur
```
`SupportedModels.BodyPix` also gives body-part segmentation.

## deeplab 0.2.2: semantic segmentation
```js
const model = await deeplab.load({ base: "pascal", quantizationBytes: 2 });   // "pascal" | "cityscapes" | "ade20k"
const { legend, height, width, segmentationMap } = await model.segment(img);  // segmentationMap: Uint8ClampedArray RGBA
```

## depth-estimation 0.0.4: portrait depth
```js
const estimator = await depthEstimation.createEstimator(depthEstimation.SupportedModels.ARPortraitDepth);
const depthMap = await estimator.estimateDepth(img, { minDepth: 0, maxDepth: 1 });
// depthMap.toCanvasImageSource() / toArray() / toTensor()
```
Needs `@tensorflow-models/body-segmentation` loaded first (peer dependency).

## knn-classifier 1.2.6: few-shot classes from embeddings
```js
const classifier = knnClassifier.create();
classifier.addExample(net.infer(img, true), "classA");       // tensor stored internally
const { label, classIndex, confidences } = await classifier.predictClass(net.infer(img2, true), k = 3);
classifier.getClassExampleCount(); classifier.clearClass("classA"); classifier.dispose();
```

## Self-hosting model files
1. Open the default model URL the package uses (the README/source lists it). For tfhub.dev
   models, append `?tfjs-format=file` to get `model.json`, then download every shard in its
   `weightsManifest[].paths`.
2. Serve `model.json` and the shards from the same folder on your origin (no CORS problems).
3. Pass that URL as `modelUrl` (`detectorModelUrl` / `landmarkModelUrl` for two-stage detectors).
Weight files are cached by the browser after the first load.
