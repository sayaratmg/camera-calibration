# WideLensFixer

A simple OpenCV project for camera calibration and lens distortion correction using a printed chessboard pattern and a recorded calibration video.

## Features
- Detects chessboard corners from a calibration video
- Estimates camera intrinsic parameters
- Computes lens distortion coefficients
- Corrects lens distortion in the input video
- Saves detected calibration frames for verification
- Saves before/after comparison results for visual inspection

## Project Structur

```bash
data/
output/
calibrate_camera.py
distortion_correction.py
README.md
requirements.txt
