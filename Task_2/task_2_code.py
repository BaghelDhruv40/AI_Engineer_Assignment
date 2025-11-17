"""
task_2_code.py
Detect missing objects: compare X.jpg (before) vs X~2.jpg (after),
draw polygons / bounding boxes around missing objects and save as X~3.jpg.
Usage:
  - Put input images in `task_2_input/`
  - Run: python task_2_code.py
  - Output written to: task_2_output/
Notes:
  - Uses absdiff -> threshold -> morphological -> contour filtering
  - Tunable thresholds and area filter provided
"""

import os
import cv2
import numpy as np
from tqdm import tqdm

INPUT_DIR = "task_2_input"
OUTPUT_DIR = "task_2_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESH = 30           # intensity difference threshold
MIN_AREA = 400        # minimum contour area to consider (tweakable)
KERNEL_SIZE = (5,5)

def safe_read(path):
    im = cv2.imread(path)
    if im is None:
        raise FileNotFoundError(path)
    return im

def highlight_changes(before_bgr, after_bgr):
    b_gray = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY)
    a_gray = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(b_gray, a_gray)
    _, th = cv2.threshold(diff, THRESH, 255, cv2.THRESH_BINARY)

    # Morphological clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL_SIZE)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros_like(th)
    draws = after_bgr.copy()
    changes = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA:
            continue
        # Optional: approximate polygon for nicer boundaries
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)
        cv2.rectangle(draws, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.drawContours(mask, [approx], -1, 255, -1)
        changes.append({"bbox": [int(x), int(y), int(w), int(h)], "area": int(area)})

    return draws, mask, changes

def process_all(input_dir=INPUT_DIR, output_dir=OUTPUT_DIR):
    files = sorted(os.listdir(input_dir))
    # find 'before' files (X.jpg) - ignore ones with ~2 or ~3 in them
    before_files = [f for f in files if f.lower().endswith(".jpg") and "~2" not in f and "~3" not in f]

    for bf in tqdm(before_files, desc="Task2 images"):
        base = bf[:-4]
        after_name = f"{base}~2.jpg"
        if after_name not in files:
            print(f"[WARN] after-file {after_name} missing for {bf}, skipping.")
            continue

        try:
            before = safe_read(os.path.join(input_dir, bf))
            after = safe_read(os.path.join(input_dir, after_name))
        except FileNotFoundError as e:
            print("[ERROR]", e)
            continue

        result_img, mask, changes = highlight_changes(before, after)

        out_name = f"{base}~3.jpg"
        cv2.imwrite(os.path.join(output_dir, out_name), result_img)

        # Optionally save mask for debugging
        cv2.imwrite(os.path.join(output_dir, f"{base}_diffmask.png"), mask)

        print(f"[INFO] {base}: {len(changes)} changes detected.")

if __name__ == "__main__":
    process_all()
    print("Done. Outputs in", OUTPUT_DIR)
