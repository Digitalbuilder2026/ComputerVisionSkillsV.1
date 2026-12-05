# Sources (scraped with Firecrawl, 2026-12-05)

- OpenCV 5.x documentation root: https://docs.opencv.org/5.x/
  - Python tutorials: https://docs.opencv.org/5.x/py_tutorials/py_tutorials.html
  - Main modules API: https://docs.opencv.org/5.x/main_modules/api_root.html
  - Extra (contrib) modules: https://docs.opencv.org/5.x/extra_modules/api_root.html
- OpenCV 4 → 5 migration guide: https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration
- What's new in 5.1: https://github.com/opencv/opencv/wiki/OpenCV-5.1
- Change logs: https://github.com/opencv/opencv/wiki/OpenCV-Change-Logs
- OpenCV 5 announcement: https://opencv.org/opencv-5/
- Releases: https://opencv.org/releases/
- Model zoo: https://github.com/opencv/opencv_zoo

Verified locally: `opencv-python-headless==5.1.0.95` and `opencv-contrib-python-headless==5.1.0.95`
(attribute presence, docstrings, and the SKILL.md snippets run in `tests/`).

To re-verify after a new release:
```bash
pip index versions opencv-python
python -c "import cv2; print(cv2.__version__); help(cv2.dnn.readNetFromONNX)"
```
