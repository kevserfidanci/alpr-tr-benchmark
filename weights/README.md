# Released detector weights

Single-class (`license_plate`) Ultralytics checkpoints trained on Roboflow Universe
"License Plate Recognition" (rxg4e), **version 1**, 20 epochs, batch 16, imgsz 640,
seed 0, optimizer auto (resolved by Ultralytics to AdamW, lr 0.002), Ultralytics 8.4.48. The full training arguments and
per-epoch logs are embedded in each file; `scripts/extract_training_logs.py` exports
them to `results/training/` without executing the checkpoint.

| File | Model | Best epoch | mAP@0.5 | mAP@0.5:0.95 | P | R |
|---|---|---|---|---|---|---|
| y8_b16_best.pt  | YOLOv8n  | 20 | 0.982 | 0.697 | 0.985 | 0.960 |
| y9_b16_best.pt  | YOLOv9t  | 20 | 0.982 | 0.698 | 0.983 | 0.956 |
| y10_b16_best.pt | YOLOv10n | 20 | 0.978 | 0.692 | 0.973 | 0.937 |
| y11_b16_best.pt | YOLO11n  | 20 | 0.982 | 0.691 | 0.986 | 0.954 |
| y12_b16_best.pt | YOLOv12n | 20 | 0.981 | 0.693 | 0.982 | 0.955 |
| y26_b16_best.pt | YOLO26n  | 20 | 0.984 | 0.698 | 0.973 | 0.948 |

Validation split: 2,048 images. Models were trained on Kaggle with one or two GPUs
(the `device` argument differs between checkpoints), so training times are not reported
or compared.

Integrity: `sha256sum -c SHA256SUMS`.
