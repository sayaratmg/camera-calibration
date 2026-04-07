import cv2 as cv
import numpy as np
import os


video_path = 'data/chessboard.mp4'
chessboard_size = (7, 7)
square_size = 0.025

# Output folders
output_dir = 'output/calibration_frames'
os.makedirs(output_dir, exist_ok=True)

# Resize factor for faster detection
# Your video is 4K, so detecting on a smaller image is much faster.
resize_scale = 0.25

# Check every N-th frame
frame_step = 15
min_valid_frames = 8

objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

objpoints = []   # 3D points in the real world
imgpoints = []   # 2D points in the image

cap = cv.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

frame_count = 0
used_frame_count = 0
image_size = None

# Termination criteria for corner refinement
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Chessboard detection flags
flags = cv.CALIB_CB_ADAPTIVE_THRESH + cv.CALIB_CB_NORMALIZE_IMAGE

print("Starting chessboard detection...")
print(f"Using chessboard inner corners: {chessboard_size}")
print(f"Frame step: every {frame_step} frames")
print(f"Resize scale: {resize_scale}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # Only process every N-th frame
    if frame_count % frame_step != 0:
        continue

    # Resize frame for faster detection
    small = cv.resize(frame, None, fx=resize_scale, fy=resize_scale)
    gray_small = cv.cvtColor(small, cv.COLOR_BGR2GRAY)

    # Save original image size for calibration
    if image_size is None:
        image_size = (frame.shape[1], frame.shape[0])

    # Detect chessboard corners on resized image
    found, corners = cv.findChessboardCorners(gray_small, chessboard_size, flags)

    if found:
        # Refine corners on the resized image
        corners = cv.cornerSubPix(gray_small, corners, (11, 11), (-1, -1), criteria)

        # Scale corners back to original 4K image size
        corners_original = corners / resize_scale

        objpoints.append(objp)
        imgpoints.append(corners_original)

        # Draw for visualization
        vis = frame.copy()
        cv.drawChessboardCorners(vis, chessboard_size, corners_original, found)

        save_path = os.path.join(output_dir, f'frame_{used_frame_count:03d}.jpg')
        cv.imwrite(save_path, vis)

        used_frame_count += 1
        print(f"Used frame {frame_count}: corners detected")

cap.release()

print(f"\nTotal selected frames: {used_frame_count}")

if used_frame_count < min_valid_frames:
    print("Not enough valid chessboard frames for calibration.")
    print("Try these:")
    print("1. Make sure the whole board is visible")
    print("2. Use better lighting")
    print("3. Move the board to different angles")
    print("4. Keep the board flat")
    exit()
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv.calibrateCamera(
    objpoints, imgpoints, image_size, None, None
)
total_error = 0.0

for i in range(len(objpoints)):
    projected_points, _ = cv.projectPoints(
        objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
    )
    error = cv.norm(imgpoints[i], projected_points, cv.NORM_L2) / len(projected_points)
    total_error += error

rmse = total_error / len(objpoints)

# Extract intrinsic parameters
fx = camera_matrix[0, 0]
fy = camera_matrix[1, 1]
cx = camera_matrix[0, 2]
cy = camera_matrix[1, 2]

# Distortion coefficients
dist = dist_coeffs.ravel()

print("\n=== CAMERA CALIBRATION RESULT ===")
print(f"Number of used images: {len(objpoints)}")
print(f"RMSE: {rmse:.6f}")

print("\nCamera Matrix:")
print(camera_matrix)

print("\nDistortion Coefficients:")
print(dist)

print(f"\nfx = {fx}")
print(f"fy = {fy}")
print(f"cx = {cx}")
print(f"cy = {cy}")

# Safely print distortion values
print("\nNamed Distortion Coefficients:")
if len(dist) > 0:
    print(f"k1 = {dist[0]}")
if len(dist) > 1:
    print(f"k2 = {dist[1]}")
if len(dist) > 2:
    print(f"p1 = {dist[2]}")
if len(dist) > 3:
    print(f"p2 = {dist[3]}")
if len(dist) > 4:
    print(f"k3 = {dist[4]}")

np.savez(
    'output/calibration_result.npz',
    camera_matrix=camera_matrix,
    dist_coeffs=dist_coeffs,
    rmse=rmse,
    fx=fx,
    fy=fy,
    cx=cx,
    cy=cy
)

print("\nCalibration result saved to output/calibration_result.npz")
print("Detected chessboard images saved in output/calibration_frames/")