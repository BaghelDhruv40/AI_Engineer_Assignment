"""
task_1_code.py
Matches the EXACT behavior shown in the sample-output folder.

The pipeline:
1. Read RGB (_Z.JPG)
2. Read Thermal (_T.JPG)
3. Resize thermal to match RGB HEIGHT (keeping aspect ratio)
4. Pad thermal left/right with black borders to match RGB WIDTH
5. Save padded result as XXXX_AT.JPG
6. Make a colormap version of the aligned thermal
7. Alpha-blend with RGB → save XXXX_overlay.JPG
"""

import cv2
import numpy as np
import os
from tqdm import tqdm

INPUT_DIR = "task_1_input"
OUTPUT_DIR = "task_1_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def read_img(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img


def resize_and_letterbox(thermal, target_h, target_w):
    """
    Resize thermal image to match RGB height (keep aspect ratio),
    then pad left/right with black so its width matches RGB width.
    """

    h, w = thermal.shape[:2]

    # scale factor to match height
    scale = target_h / h
    new_w = int(w * scale)

    # resize thermal to (new_w, target_h)
    resized = cv2.resize(thermal, (new_w, target_h))

    # If resized width is smaller than target width → pad left/right
    if new_w < target_w:
        total_pad = target_w - new_w
        pad_left = total_pad // 2
        pad_right = total_pad - pad_left

        padded = cv2.copyMakeBorder(
            resized,
            top=0,
            bottom=0,
            left=pad_left,
            right=pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )
        return padded

    # If it's slightly bigger (unlikely), center-crop width
    if new_w > target_w:
        start = (new_w - target_w) // 2
        padded = resized[:, start:start + target_w]
        return padded

    return resized


def create_overlay(rgb, thermal_aligned, alpha=0.45):
    """Create colored thermal overlay."""
    gray = cv2.cvtColor(thermal_aligned, cv2.COLOR_BGR2GRAY)
    colored = cv2.applyColorMap(
        cv2.equalizeHist(gray),
        cv2.COLORMAP_JET
    )
    blended = cv2.addWeighted(rgb, 1 - alpha, colored, alpha, 0)
    return blended


def process_all():
    files = sorted(os.listdir(INPUT_DIR))
    z_files = [f for f in files if f.endswith("_Z.JPG") or f.endswith("_Z.jpg")]

    for zf in tqdm(z_files, desc="Task 1"):
        base = zf[:-6]  # strip '_Z.JPG'

        # Find thermal version
        t_path = None
        for ext in ["JPG", "jpg", "JPEG", "jpeg"]:
            cand = f"{base}_T.{ext}"
            full = os.path.join(INPUT_DIR, cand)
            if os.path.exists(full):
                t_path = full
                break

        if t_path is None:
            print(f"[WARN] No thermal image found for {base}")
            continue

        rgb = read_img(os.path.join(INPUT_DIR, zf))
        therm = read_img(t_path)

        rgb_h, rgb_w = rgb.shape[:2]

        # Step 1: Resize + pad thermal to match height + width
        therm_aligned = resize_and_letterbox(therm, rgb_h, rgb_w)

        # Step 2: Save AT image
        at_path = os.path.join(OUTPUT_DIR, f"{base}_AT.JPG")
        cv2.imwrite(at_path, therm_aligned)

        # Step 3: Create overlay
        overlay = create_overlay(rgb, therm_aligned)
        overlay_path = os.path.join(OUTPUT_DIR, f"{base}_overlay.JPG")
        cv2.imwrite(overlay_path, overlay)

    print("\nDone! Outputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    process_all()
