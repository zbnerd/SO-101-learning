"""Kaggle only. Verify the pinned Ultralytics wheel, model and segmentation interface."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

VERSION = "8.3.228"
WHEEL = f"ultralytics-{VERSION}-py3-none-any.whl"
WHEEL_HASH = "eb90fb08567c15a797b0f0dfe66281af2a0766b40c8db056ddbb699119306cb6"
ROOT = Path("/kaggle/input")
PACKAGE = Path("/kaggle/temp/so101_ultralytics") / VERSION
OUT = Path("/kaggle/working/yolo_check")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def install(wheel):
    if digest(wheel) != WHEEL_HASH:
        raise ValueError("Unexpected wheel")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                    "--target", str(PACKAGE), "--upgrade", str(wheel)], check=True)


def load_model(path, device):
    os.environ.update(YOLO_OFFLINE="True", YOLO_AUTOINSTALL="False",
                      YOLO_CONFIG_DIR=f"/kaggle/temp/so101_yolo_{device}")
    sys.path.insert(0, str(PACKAGE))
    import ultralytics
    from ultralytics import YOLO, settings
    if ultralytics.__version__ != VERSION:
        raise RuntimeError(ultralytics.__version__)
    settings.update({"sync": False})
    model = YOLO(str(path), task="segment")
    assert model.task == "segment" and len(model.names) == 80
    return model


def predict(model, bgr, device):
    result, = model.predict(bgr, device=device, imgsz=640, conf=0.10, iou=0.70,
                            retina_masks=True, half=False, verbose=False, save=False,
                            augment=False, max_det=100)
    assert result.orig_shape == (480, 640) and result.boxes is not None
    count = len(result.boxes)
    assert result.boxes.xyxy.shape == (count, 4)
    if count:
        assert result.masks.data.shape == (count, 480, 640)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                    "-d", str(OUT), f"ultralytics=={VERSION}"], check=True)
    install(OUT / WHEEL)
    path, = ROOT.rglob("yolo11n-seg.pt")
    model = load_model(path, "cpu")
    import torch
    import cv2
    import scipy
    torch.set_num_threads(2)
    probe = predict(model, np.zeros((480, 640, 3), dtype=np.uint8), "cpu")
    record = dict(source_sha256=digest(Path(__file__)), wheel_sha256=WHEEL_HASH,
                  ultralytics=VERSION, weight_sha256=digest(path), weight_bytes=path.stat().st_size,
                  task=model.task, classes=len(model.names), torch=torch.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, opencv=cv2.__version__, device=str(probe.boxes.data.device),
                  interface="single zero image, no research data", orig_shape=probe.orig_shape,
                  boxes_shape=list(probe.boxes.xyxy.shape), masks_present=probe.masks is not None)
    (OUT/"model_check.json").write_text(json.dumps(record, indent=2)+"\n")
    print(record)


if __name__ == "__main__":
    main()
