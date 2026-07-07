import os
import sys
import time
import warnings
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Global Configuration
TARGET_SIZE = (224, 224)
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
INTERPOLATION = cv2.INTER_LANCZOS4

# Mild Augmentation Hyperparameters
ROTATION_ANGLES = [15, -15]
ZOOM_FACTOR = 0.10
BRIGHTNESS_RANGE = (0.80, 1.20)
SHIFT_RANGE = 0.05


def validate_image(image_path: str) -> bool:
    path = Path(image_path)
    if path.suffix.lower() not in SUPPORTED_EXTS:
        print(f"  [SKIP] Unsupported format: {path.name}")
        return False
    if not path.is_file():
        print(f"  [SKIP] File not found: {image_path}")
        return False
        
    img = cv2.imread(str(path))
    if img is None:
        print(f"  [WARN] Corrupted / unreadable image: {path.name}")
        return False
    if img.shape[0] < 10 or img.shape[1] < 10:
        print(f"  [WARN] Degenerate image size: {path.name}")
        return False
    return True


def preprocess_image(image: np.ndarray) -> np.ndarray:
    resized = cv2.resize(image, TARGET_SIZE, interpolation=INTERPOLATION)

    if len(resized.shape) == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    elif resized.shape[2] == 4:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGRA2RGB)
    else:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    assert resized.shape == (TARGET_SIZE[0], TARGET_SIZE[1], 3)
    return resized.astype(np.float32) / 255.0


def augment_image(image: np.ndarray) -> dict:
    h, w = image.shape[:2]
    augmented = {}

    # Horizontal Flip
    augmented["flip"] = np.fliplr(image).copy()

    # Rotation
    centre = (w / 2.0, h / 2.0)
    for angle in ROTATION_ANGLES:
        M = cv2.getRotationMatrix2D(centre, angle, scale=1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=INTERPOLATION, borderMode=cv2.BORDER_REFLECT_101)
        augmented[f"rot{angle}".replace("+", "")] = rotated

    # Random Zoom
    zoom = 1.0 + np.random.uniform(-ZOOM_FACTOR, ZOOM_FACTOR)
    new_h, new_w = int(h * zoom), int(w * zoom)
    zoomed = cv2.resize(image, (new_w, new_h), interpolation=INTERPOLATION)

    if zoom > 1.0:
        y_start = (new_h - h) // 2
        x_start = (new_w - w) // 2
        zoomed = zoomed[y_start:y_start + h, x_start:x_start + w]
    else:
        pad_y = (h - new_h) // 2
        pad_x = (w - new_w) // 2
        zoomed = cv2.copyMakeBorder(zoomed, pad_y, h - new_h - pad_y, pad_x, w - new_w - pad_x, cv2.BORDER_REFLECT_101)
        zoomed = zoomed[:h, :w]
    augmented["zoom"] = zoomed

    # Brightness Adjustment
    factor = np.random.uniform(*BRIGHTNESS_RANGE)
    augmented["bright"] = np.clip(image * factor, 0.0, 1.0).astype(np.float32)

    # Shifts
    tx = np.random.uniform(-SHIFT_RANGE, SHIFT_RANGE) * w
    ty = np.random.uniform(-SHIFT_RANGE, SHIFT_RANGE) * h
    M_shift = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
    augmented["shift"] = cv2.warpAffine(image, M_shift, (w, h), flags=INTERPOLATION, borderMode=cv2.BORDER_REFLECT_101)

    return augmented


def save_image(image: np.ndarray, output_path: str) -> bool:
    try:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img_uint8 = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
        return cv2.imwrite(str(out), img_bgr)
    except Exception as e:
        print(f"  [ERROR] Could not save {output_path}: {e}")
        return False


def process_dataset(input_folder: str, output_folder: str) -> dict:
    input_root = Path(input_folder)
    output_root = Path(output_folder)
    
    csv_path = input_root / "FP.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV metadata file missing: {csv_path}")
        
    df = pd.read_csv(csv_path)
    grade_map = {0: "No_DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative_DR"}

    stats = {"total": 0, "ok": 0, "aug": 0, "skip": 0, "fail": 0}
    all_files = []
    
    for _, row in df.iterrows():
        img_path = input_root / row['image']
        if img_path.suffix.lower() in SUPPORTED_EXTS:
            all_files.append((img_path, grade_map[row['grade']]))
            
    stats["total"] = len(all_files)
    if stats["total"] == 0:
        return stats

    print(f"Processing dataset pipeline: Parsing {stats['total']} assets...")
    start_time = time.time()

    for idx, (img_path, class_name) in enumerate(all_files, start=1):
        if idx % 50 == 0 or idx == 1:
            print(f"  [{idx}/{stats['total']}] processing: {img_path.name}")

        if not validate_image(str(img_path)):
            stats["skip"] += 1
            continue

        raw = cv2.imread(str(img_path))
        if raw is None:
            stats["skip"] += 1
            continue
        try:
            processed = preprocess_image(raw)
        except Exception:
            stats["skip"] += 1
            continue

        stem = img_path.stem
        out_dir = output_root / class_name
        
        if save_image(processed, str(out_dir / f"{stem}.png")):
            stats["ok"] += 1
        else:
            stats["fail"] += 1

        try:
            for suffix, aug_img in augment_image(processed).items():
                if save_image(aug_img, str(out_dir / f"{stem}_{suffix}.png")):
                    stats["aug"] += 1
                else:
                    stats["fail"] += 1
        except Exception:
            continue

    print(f"\nExecution finished in {time.time() - start_time:.1f}s.")
    return stats


if __name__ == "__main__":
    INPUT_FOLDER = "Data"
    OUTPUT_FOLDER = "Processed_Dataset"
    
    if len(sys.argv) == 3:
        INPUT_FOLDER, OUTPUT_FOLDER = sys.argv[1], sys.argv[2]
        
    summary = process_dataset(INPUT_FOLDER, OUTPUT_FOLDER)
    if summary.get("ok", 0) == 0:
        sys.exit(1)