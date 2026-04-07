import cv2 as cv
import numpy as np
import os

video_path = 'data/chessboard.mp4'
calib_path = 'output/calibration_result.npz'
output_video_path = 'output/undistorted_video.mp4'
output_compare_image = 'output/before_after.jpg'

os.makedirs('output', exist_ok=True)

# Resize final comparison video to make file size much smaller
output_scale = 0.35   # try 0.35 first; if still big, use 0.25
output_fps = 10       # lower fps = smaller file


if not os.path.exists(calib_path):
    print("Error: calibration_result.npz not found.")
    print("Run calibrate_camera.py first.")
    exit()

data = np.load(calib_path)
camera_matrix = data['camera_matrix']
dist_coeffs = data['dist_coeffs']

print("Loaded calibration result.")

cap = cv.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

new_camera_matrix, roi = cv.getOptimalNewCameraMatrix(
    camera_matrix, dist_coeffs, (width, height), 1, (width, height)
)

# Precompute undistortion map
map1, map2 = cv.initUndistortRectifyMap(
    camera_matrix,
    dist_coeffs,
    None,
    new_camera_matrix,
    (width, height),
    cv.CV_32FC1
)

# Final combined frame size (side-by-side, then scaled down)
combined_width = width * 2
combined_height = height

small_width = int(combined_width * output_scale)
small_height = int(combined_height * output_scale)

# Video writer
fourcc = cv.VideoWriter_fourcc(*'mp4v')
writer = cv.VideoWriter(output_video_path, fourcc, output_fps, (small_width, small_height))

frame_index = 0
saved_preview = False

print("Starting distortion correction...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    undistorted = cv.remap(frame, map1, map2, interpolation=cv.INTER_LINEAR)

    left = frame.copy()
    right = undistorted.copy()

    cv.putText(left, 'Original', (30, 60),
               cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv.putText(right, 'Undistorted', (30, 60),
               cv.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    combined = np.hstack((left, right))

    # Resize to reduce file size
    combined_small = cv.resize(combined, (small_width, small_height))

    writer.write(combined_small)

    # Save one preview image
    if not saved_preview and frame_index == 60:
        cv.imwrite(output_compare_image, combined_small)
        saved_preview = True
        print(f"Saved comparison image: {output_compare_image}")

    frame_index += 1

cap.release()
writer.release()

print(f"Saved undistorted comparison video: {output_video_path}")