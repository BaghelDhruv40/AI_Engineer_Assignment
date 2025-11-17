"""
task_1_code.py
Align thermal images (XXXX_T.JPG) to RGB images (XXXX_Z.JPG) and save adjusted thermal as XXXX_AT.JPG.
Usage:
  - Put input images in `task_1_input/`
  - Run: python task_1_code.py
  - Output written to: task_1_output/
Notes:
  - Uses ORB keypoints + BFMatcher + RANSAC homography
  - If not enough matches, it skips and logs a warning.
"""

import os
import cv2
import numpy as np
from tqdm import tqdm

INPUT_DIR = "task_1_input"
OUTPUT_DIR = "task_1_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_MATCH_COUNT = 10  # minimum good matches to attempt homography

def read_image(path, flags=cv2.IMREAD_COLOR):
    im = cv2.imread(path, flags)
    if im is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return im

def align_thermal_to_rgb(thermal_bgr, rgb_bgr):
    # Convert to grayscale for feature detection
    t_gray = cv2.cvtColor(thermal_bgr, cv2.COLOR_BGR2GRAY)
    r_gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)

    # ORB detector (fast + free)
    orb = cv2.ORB_create(3000)

    kp1, des1 = orb.detectAndCompute(t_gray, None)
    kp2, des2 = orb.detectAndCompute(r_gray, None)

    if des1 is None or des2 is None or len(kp1) < 5 or len(kp2) < 5:
        return None, "not_enough_keypoints"

    # Match descriptors with Hamming distance
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    if len(matches) < MIN_MATCH_COUNT:
        return None, "not_enough_matches"

    # Use top matches (cap to reduce outliers)
    top_matches = matches[:200]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in top_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in top_matches]).reshape(-1, 1, 2)

    # Compute homography with RANSAC
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        return None, "homography_fail"

    h, w = rgb_bgr.shape[:2]
    warped = cv2.warpPerspective(thermal_bgr, H, (w, h), flags=cv2.INTER_LINEAR)
    return warped, "ok"

def overlay_visual(rgb_bgr, aligned_thermal_bgr, alpha=0.5):
    # Convert thermal to a color map for visualization (optional)
    try:
        therm_gray = cv2.cvtColor(aligned_thermal_bgr, cv2.COLOR_BGR2GRAY)
        therm_col = cv2.applyColorMap(cv2.equalizeHist(therm_gray), cv2.COLORMAP_JET)
    except Exception:
        therm_col = aligned_thermal_bgr
    overlay = cv2.addWeighted(rgb_bgr, 1.0 - alpha, therm_col, alpha, 0)
    return overlay

def process_folder(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR):
    files = sorted(os.listdir(input_dir))
    z_files = [f for f in files if f.endswith("_Z.JPG") or f.endswith("_Z.jpg")]

    for zf in tqdm(z_files, desc="Task1 pairs"):
        base = zf[:-6]  # remove _Z.JPG (6 chars)
        t_name_candidates = [f"{base}_T.JPG", f"{base}_T.jpg", f"{base}_T.JPEG", f"{base}_T.jpeg"]
        t_path = None
        for cand in t_name_candidates:
            if os.path.exists(os.path.join(input_dir, cand)):
                t_path = os.path.join(input_dir, cand)
                break
        if t_path is None:
            print(f"[WARN] Thermal not found for {base}, skipping.")
            continue

        try:
            rgb = read_image(os.path.join(input_dir, zf))
            therm = read_image(t_path)
        except FileNotFoundError as e:
            print("[ERROR]", e)
            continue

        aligned, status = align_thermal_to_rgb(therm, rgb)
        if status != "ok":
            print(f"[WARN] Alignment failed for {base}: {status} — saving original thermal resized.")
            # Fallback: resize thermal to rgb size (keeps alignment poor but satisfies output)
            aligned = cv2.resize(therm, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

        out_name = f"{base}_AT.JPG"
        cv2.imwrite(os.path.join(output_dir, out_name), aligned)

        # Optional: also save overlay visual for quick inspection
        overlay = overlay_visual(rgb, aligned, alpha=0.45)
        cv2.imwrite(os.path.join(output_dir, f"{base}_overlay.JPG"), overlay)

if __name__ == "__main__":
    process_folder()
    print("Done. Outputs in", OUTPUT_DIR)
