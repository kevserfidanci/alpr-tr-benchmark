# Audit of the thesis code (alpr_ultimate_v5_1.py) and resulting changes

Plate strings are personal data under the Turkish Personal Data Protection Law (KVKK).
No real plate appears in this repository; examples use `XX` for the province code or
are synthetic.

The numbers in the paper are produced by this repository, not by the thesis code. This
file lists what was found in v5.1 and how it was handled.

## A. Ground truth used inside the pipeline (fixed)

| # | v5.1 behaviour | Effect | Change |
|---|---|---|---|
| A1 | `_oyla` returns a buffered candidate that equals a GT plate if one exists | voted output and "final Levenshtein" are optimistic | GT-blind majority vote (`metrics.vote`) |
| A2 | a track's buffer is closed as soon as any reading matches GT | fewer OCR calls for correct tracks → FPS depends on GT; vote sees fewer readings | fixed 10 readings per track |
| A3 | `easy_tr`/`paddle_tr` use the raw string if it is in GT, otherwise the corrected one | channel selection depends on GT | `tr` = corrected string if valid, else raw |

## B. TR Legalization (fixed)

B1. v5.1 tried templates in the order (2,4), (2,3), (1,5), (1,4), (3,2), (3,3) and returned
the first that yielded letters+digits. Because the confusion tables map many letters to
digits, **40 of the 107 Turkish ground-truth plates are changed when the reading is already
correct** (patterns: `XX ABS 123 → XX AB 5123`, `XX K 0718 → XX KO 718`; see
`tests/test_core.py::test_v51_rewrote_correct_readings`). The new Step 4 selects the
candidate with the fewest edits and makes no correction when two different plates are
equally close. Every valid plate is now a fixed point.

B2. The extraction regex `(\d{2,5})[A-Z]{0,3}` discarded a final digit misread as a letter
(`XX ABS 12I → XX ABS 12`). The last group now keeps up to five alphanumerics.

## C. Experimental control

| # | v5.1 | Change |
|---|---|---|
| C1 | `model.track()` without `tracker=` → Ultralytics default **BoT-SORT**, while the thesis text says ByteTrack | BoT-SORT kept and set explicitly (`tracker: botsort.yaml`); the text is corrected. ByteTrack is reported as an ablation |
| C2 | `np.random` without seed in rain and night noise | `numpy.random.Generator` seeded with (seed, frame) |
| C3 | stress tests and baseline were separate runs, so the G1 values differed | G1/F-off is one run shared by both tables |
| C5 | Lanczos ×3 for every crop; a large false-positive box (≈700×580 px, V3) became ≈2100×1740 px, EasyOCR then filled the 8 GB GPU and all later calls slowed 30× | upscaled crop capped at 960 px on the longer side (affects only boxes > 320 px) |
| C4 | Lev-1/Lev-2 "tolerant" recall counted a GT plate if any reading of any track was within distance 1–2 | not reported |

## D. Data and metadata (to be confirmed / corrected in the paper)

* D1 Training data is Roboflow *License Plate Recognition* (rxg4e) **version 1**
  (10,126 images: 7,058 / 2,048 / 1,020), not v4 as written (the folder stored in the
  checkpoints is `License-Plate-Recognition-1`; v4 is the 24,242-image augmented export).
* D2 Checkpoints differ in the number of training GPUs (`device`), so training times are
  not comparable and are not reported.
* D3 The first `y10_b16_best.pt` supplied was a 9-epoch run on dataset v4. The released
  YOLOv10n checkpoint is a new 20-epoch run on v1 with the same protocol (Kaggle,
  2026-11-29; mAP@0.5:0.95 = 0.692). The thesis value 0.683 belongs to an earlier,
  unavailable run and is not used.
* D4 YOLO26n precision is 0.973 (thesis table: 0.974); YOLO11n training time 0.506 h
  (0.508).
* D5 Ground-truth lists: one plate (V4) is not Turkish; five pairs of plates within the
  same video differ by one character (three in V2, two in V4). They were kept as listed
  by the annotator; matching is exact.
* D7 Test-video lengths: the local files have 3,245 / 2,043 / 5,826 / 5,217 frames
  (V1–V4). The thesis table gives 3,245 / 432 / ~1,200 / ~5,000; the thesis text itself
  reports a run over 2,043 frames for V2, so the table values are wrong, not the files.
* D6 Clip boundaries in the source videos are not recorded.
* D8 Thesis environment (student's `pip list`): paddleocr 2.6.1.3 (default PP-OCRv3
  models), **paddlepaddle 2.6.2 CPU build** (PaddleOCR ran on the CPU despite
  `use_gpu=True`), ultralytics 8.4.14, torch 2.5.1+cu121, easyocr 1.7.2. This repository
  uses paddleocr 2.9.1 on the GPU with the same model generation (`PP-OCRv3`, set by
  `pipeline.paddle_ocr_version`).
* D9 Diagnostics on YOLOv9t/V1 (28 plates, PaddleOCR any-read raw): ByteTrack + PP-OCRv4
  21, ByteTrack + PP-OCRv3 21, BoT-SORT + PP-OCRv4 24, BoT-SORT + PP-OCRv3 24; OCR on
  every frame 25. Two plates are never read exactly in any configuration, so the thesis
  value of 28/28 cannot be reproduced with v5.1 and is not used.
