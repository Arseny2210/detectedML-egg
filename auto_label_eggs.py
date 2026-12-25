import random
from pathlib import Path
import cv2
import numpy as np

SRC_DIR = Path("/Users/arseny/university/ML/dataset")
DST_DIR = Path("/Users/arseny/university/ML/Egg_Detection/dataset_eggs")


def detect_eggs_opencv(img_bgr):
    """Находит коричневые яйца в лотке, разделяя касающиеся яйца эрозией."""
    h, w = img_bgr.shape[:2]
    img_area = h * w

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([3, 75, 20], dtype=np.uint8)
    upper = np.array([24, 255, 245], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    # Убираем мелкий шум
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    # Сильная эрозия разделяет касающиеся друг друга яйца на полном лотке
    erode_r = 15
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r * 2 + 1, erode_r * 2 + 1))
    eroded = cv2.erode(mask, k_erode)

    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.002 or area > img_area * 0.12:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Компенсируем эрозию, расширяя рамку обратно до границ яйца
        x1 = max(0, x - erode_r)
        y1 = max(0, y - erode_r)
        x2 = min(w, x + bw + erode_r)
        y2 = min(h, y + bh + erode_r)
        bw_full = x2 - x1
        bh_full = y2 - y1

        aspect = max(bw_full, bh_full) / max(1, min(bw_full, bh_full))
        if aspect > 1.9:
            continue

        xc = (x1 + bw_full / 2.0) / w
        yc = (y1 + bh_full / 2.0) / h
        wn = bw_full / w
        hn = bh_full / h
        boxes.append((0, xc, yc, wn, hn))
    return boxes


def main():
    photos = sorted(SRC_DIR.glob("*.jpeg"))
    random.seed(42)
    random.shuffle(photos)

    n = len(photos)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    splits = {
        "train": photos[:n_train],
        "val": photos[n_train : n_train + n_val],
        "test": photos[n_train + n_val :],
    }

    for split in splits:
        (DST_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Удаляем старые .cache файлы, чтобы YOLO перечитала новые метки
    for cache in (DST_DIR / "labels").glob("*.cache"):
        cache.unlink(missing_ok=True)

    total_boxes = 0
    zero_box_imgs = 0
    for split, items in splits.items():
        for idx, p in enumerate(items):
            img = cv2.imread(str(p))
            if img is None:
                continue
            boxes = detect_eggs_opencv(img)
            total_boxes += len(boxes)
            if len(boxes) == 0:
                zero_box_imgs += 1

            stem = f"{split}_{idx:04d}"
            out_img = DST_DIR / "images" / split / f"{stem}.jpg"
            out_lbl = DST_DIR / "labels" / split / f"{stem}.txt"
            if not out_img.exists():
                cv2.imwrite(str(out_img), img)

            lines = [f"{c} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}" for c, xc, yc, wn, hn in boxes]
            out_lbl.write_text("\n".join(lines), encoding="utf-8")

    data_yaml = DST_DIR / "data.yaml"
    data_yaml.write_text(
        f"path: {DST_DIR}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnc: 1\nnames: ['egg']\n",
        encoding="utf-8",
    )
    print(f"Готово! Всего фото: {n} (train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])})")
    print(f"Всего размечено яиц: {total_boxes}, фото без яиц (background): {zero_box_imgs}")


if __name__ == "__main__":
    main()
