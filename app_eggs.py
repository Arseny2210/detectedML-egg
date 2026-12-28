import argparse
import base64
from io import BytesIO
import os
from pathlib import Path

import uvicorn
import torchvision.ops as ops

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from PIL import Image, ImageOps
from PIL.Image import open as open_image

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "settings"))

from ultralytics import YOLO


def create_app(weights):
    model = YOLO(weights)
    app = FastAPI(title="Детектирование яиц и поиск пустых ячеек")

    @app.get("/")
    def home():
        return FileResponse(ROOT / "templates" / "eggs.html")

    @app.post("/detect")
    def detect(
        photo: bytes = Body(media_type="application/octet-stream"),
        confidence: float = Query(0.1, ge=0.01, le=1.0),
        total_cells: int = Query(10, ge=1, le=60),
    ):
        try:
            with open_image(BytesIO(photo), formats=("JPEG", "PNG")) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(400, "Не удалось открыть фото. Выберите JPG или PNG.") from None

        result = model.predict(
            image, 
            conf=confidence, 
            iou=0.45, #Порог пересечения рамок при подавлении дубликатов
            max_det=100, 
            imgsz=640, 
            device="cpu", 
            verbose=False
        )[0]
        
        #удаление дубликатов
        if len(result.boxes) > 1:
            keep = ops.nms(result.boxes.xyxy, result.boxes.conf, 0.45)
            result = result[keep]

        # Отфильтровываем гигантские или слишком вытянутые ложные рамки (например, фон стола)
        if len(result.boxes) > 0:
            img_w, img_h = image.size
            img_area = img_w * img_h
            valid_idx = []
            for i, box in enumerate(result.boxes.xyxy):
                bw = float(box[2] - box[0])
                bh = float(box[3] - box[1])
                area_ratio = (bw * bh) / img_area #площадь рамки
                #aspect - вытянутость рамки чтобы не брать участки стола в рамку 
                aspect = max(bw, bh) / max(1.0, min(bw, bh))
                if 0.005 <= area_ratio <= 0.14 and aspect <= 1.85:
                    valid_idx.append(i)
            result = result[valid_idx]

        cls_ids = result.boxes.cls.tolist() if len(result.boxes) > 0 else []
        eggs_count = sum(1 for c in cls_ids if int(c) == 0)
        empty_cells = sum(1 for c in cls_ids if int(c) == 1)
        detected_total = eggs_count + empty_cells

        img_w, img_h = image.size
        img_area = img_w * img_h
        eggs_area_px = sum(
            float((box[2] - box[0]) * (box[3] - box[1]))
            for box, c in zip(result.boxes.xyxy, cls_ids)
            if int(c) == 0
        )
        eggs_area_percent = round((eggs_area_px / img_area) * 100, 2) if img_area > 0 else 0.0

        jpeg = BytesIO()
        Image.fromarray(result.plot()[..., ::-1]).save(jpeg, format="JPEG")
        return {
            "eggs_count": eggs_count,
            "empty_cells": empty_cells,
            "total_cells": detected_total,
            "eggs_area_px": round(eggs_area_px),
            "eggs_area_percent": eggs_area_percent,
            "image": base64.b64encode(jpeg.getvalue()).decode("ascii"),
        }

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default=None)
    args = parser.parse_args()

    if args.weights:
        weights = Path(args.weights)
    elif (ROOT / "weights" / "best.pt").exists():
        weights = ROOT / "weights" / "best.pt"
    else:
        checkpoints = list((ROOT / "runs").glob("eggs*/weights/best.pt"))
        if not checkpoints:
            raise FileNotFoundError("Не найдены обученные веса в weights/best.pt или runs/eggs*/weights/best.pt")
        weights = max(checkpoints, key=lambda path: path.stat().st_mtime)

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(create_app(weights), host="0.0.0.0", port=port)
