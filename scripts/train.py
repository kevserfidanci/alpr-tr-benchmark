#!/usr/bin/env python3
"""Re-train the six detectors with the settings stored in the released checkpoints.

Dataset: Roboflow Universe "License Plate Recognition" (roboflow-universe-projects /
license-plate-recognition-rxg4e), version 1, YOLO format, predefined split
(7,058 train / 2,048 valid / 1,020 test). Download it with the Roboflow export
(folder name License-Plate-Recognition-1) and pass its data.yaml.

    python scripts/train.py --data path/to/License-Plate-Recognition-1/data.yaml \
        --models yolov8n yolov9t yolov10n yolo11n yolo12n yolo26n --device 0

Exact bit-for-bit reproduction of the released weights is not expected (GPU
non-determinism, multi-GPU runs); use the released weights to reproduce the paper.
"""
import argparse

from ultralytics import YOLO

ARGS = dict(epochs=20, batch=16, imgsz=640, optimizer="auto", lr0=0.01, seed=0,
            patience=100, close_mosaic=10, deterministic=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--models", nargs="+",
                   default=["yolov8n", "yolov9t", "yolov10n", "yolo11n", "yolo12n", "yolo26n"])
    p.add_argument("--device", default=None)
    p.add_argument("--project", default="runs/train")
    a = p.parse_args()
    for m in a.models:
        YOLO(f"{m}.pt").train(data=a.data, device=a.device, project=a.project,
                              name=f"{m}_batch16", **ARGS)
