# Computer Vision Skills v1

Six [Agent Skills](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview) for building
computer-vision apps with Claude and Claude Code. Each skill comes from the library's own official
documentation (scraped December 2026). Its code snippets were run against the current release, and
`references/sources.md` lists the pages used and what was verified.

| Skill | Library / version | Use it for | Runs |
|---|---|---|---|
| [`opencv`](skills/opencv/SKILL.md) | OpenCV 5.1 (`opencv-python`) | edges, contours, counting, resizing, video frames, face detection (YuNet), ONNX inference with `cv2.dnn`, QR/ArUco | Python (Claude's cloud shell or your Mac) |
| [`ultralytics-yolo`](skills/ultralytics-yolo/SKILL.md) | Ultralytics 8.4 / YOLO26 | "find every person/car", tracking IDs, line counting, training on your dataset, export to ONNX/CoreML/TensorRT | Python (CPU in the cloud, `mps` on a Mac) |
| [`scikit-image`](skills/scikit-image/SKILL.md) | scikit-image 0.26 | measuring/segmenting objects, regionprops tables, watershed, denoising, registration, SSIM | Python |
| [`pillow`](skills/pillow/SKILL.md) | Pillow 13.0 | thumbnails, EXIF rotation, format conversion, drawing boxes/labels, batch cleanup | Python |
| [`opencv-js`](skills/opencv-js/SKILL.md) | OpenCV.js 5.x | OpenCV in a web page: webcam filters, contours, YuNet faces, ONNX models | Browser |
| [`tensorflow-js`](skills/tensorflow-js/SKILL.md) | TensorFlow.js 4.22 | in-browser detection (COCO-SSD or your YOLO), pose/hands/face, MobileNet, converting Keras/YOLO models | Browser / Node |

The browser skills include tested starter pages (`skills/opencv-js/assets/starter.html`,
`skills/tensorflow-js/assets/starter.html`) and a TF.js YOLO decoder (`skills/tensorflow-js/assets/yolo-tfjs.js`).

## Install

**Claude Code**: copy (or symlink) the skill folders into your personal skills folder, or into a project:
```bash
mkdir -p ~/.claude/skills && cp -R skills/* ~/.claude/skills/
```
```bash
mkdir -p .claude/skills && cp -R /path/to/ComputerVisionSkillsV.1/skills/* .claude/skills/
```
Claude loads a skill when your request matches its `description` (e.g. "count the coins in this
photo", "add YOLO detection to my webcam page").

**Claude apps (claude.ai / desktop)**: zip each skill folder (the zip must contain the folder
with its `SKILL.md`) and upload it in the Skills section of Claude's settings:
```bash
cd skills && for s in */; do zip -r "../${s%/}.zip" "$s"; done
```

## Where each kind of work runs best
- **Claude's cloud workspace (no GPU):** all Python skills on CPU; YOLO `n`/`s` inference and
  1-epoch smoke tests; building and headless-testing browser pages.
- **Claude Code on your Mac:** webcams, real training (`device="mps"`), larger models, opening the
  browser apps.
- **The user's browser:** OpenCV.js and TensorFlow.js apps. Claude writes them; the page runs
  client-side.

## Tests
```bash
pip install -r tests/requirements.txt && pytest tests/          # Python skills
```
```bash
cd tests/browser && npm i @tensorflow/tfjs@4.22.0 @tensorflow/tfjs-backend-wasm@4.22.0 @tensorflow-models/coco-ssd@2.2.3 @techstark/opencv-js@5.0.0-release.1 playwright && node run_browser_tests.js
```
The ultralytics tests download `yolo26n.pt` (set `BUS_JPG=/path/bus.jpg` to run offline). The browser
YOLO test needs a converted model (`YOLO_WEB_MODEL=...`, see `skills/tensorflow-js/references/converter.md`).

## Licenses to keep in mind
OpenCV, scikit-image (BSD-3), Pillow (MIT-CMU) and TensorFlow.js (Apache-2.0) are permissive.
**Ultralytics YOLO code and weights are AGPL-3.0**; closed-source commercial use needs an
Ultralytics Enterprise license.
