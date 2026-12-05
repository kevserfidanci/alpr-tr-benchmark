# alpr-tr-benchmark

Code, weights, configurations and logs for

> S. K. Fidancı, C. Deniz. *Real-time Turkish licence plate recognition from moving-vehicle
> video: tracker configuration, detectors, OCR engines and syntax correction evaluated
> reproducibly.* Submitted to the Journal of Real-Time Image Processing (2026).

The study extends the first author's MSc thesis (Aydın Adnan Menderes University, 2026),
supervised by the second author. The repository reproduces every table and figure of the
paper from the released weights and the four public test videos.

**Main finding.** On a laptop RTX 4060, detection + tracking take 83–88 % of the per-frame
time of the complete pipeline; the camera-motion compensation (GMC) of the default BoT-SORT
tracker alone costs 21–23 ms per frame. Switching it off (`configs/trackers/botsort_nogmc.yaml`)
raises end-to-end throughput from 21–26 to 43–71 FPS without a significant change in
recall. ByteTrack is similarly fast but loses recall because its narrower boxes crop plate
characters.

## Pipeline

```
frame ─► synthetic degradation (G1–G6, optional) ─► YOLO detector ─► tracker
      ─► plate crop (+5 % / +10 % padding) ─► pre-processing (F-off | F-on)
      ─► EasyOCR and PaddleOCR (first 10 frames of each track)
                                    offline ─► TR Legalization ─► majority vote ─► scoring
```

The pipeline is **ground-truth blind**: it only logs readings. Ground truth is used
exclusively in `src/alpr_tr/analysis.py`.

| Module | Content |
|---|---|
| `src/alpr_tr/degrade.py` | G2 30° homography, G3 rain + Koschmieder fog, G4 night (γ = 0.35, σ = 20), G5/G6 linear PSF (15/30 px), 480p/360p |
| `src/alpr_tr/enhance.py` | adaptive gamma, CLAHE (LAB, 8×8), bilateral, Laplacian sharpening, Lanczos ×3 (longer side ≤ 960 px) + unsharp masking |
| `src/alpr_tr/ocr.py` | EasyOCR / PaddleOCR 2.x wrappers; PaddleOCR runs in an isolated worker process |
| `src/alpr_tr/plate.py` | plate extraction, syntax rules, TR Legalization (minimum-edit, abstains on ties) |
| `src/alpr_tr/metrics.py` | Levenshtein, substitution alignment, Wilson CI, exact McNemar, voting |
| `src/alpr_tr/pipeline.py` | one video run → `reads.csv`, `frames.csv`, `gpu.csv`, `meta.json` |
| `src/alpr_tr/analysis.py` | scoring definitions |
| `src/alpr_tr/gpu.py` | GPU logging (nvidia-smi) and cool-down between runs |

## Metrics

* **any-read recall** – a ground-truth plate counts if *any* reading of any track equals it.
* **voted recall** – a plate counts if the majority vote of a track's ≤ 10 readings equals
  it (ties → earliest string). This is what a deployed system would output.
* **voted precision** – distinct voted strings (5–10 characters) that are ground-truth
  plates / all distinct voted strings.
* Channels: `raw` (extracted OCR string) and `tr` (TR Legalization output, raw if the
  layer makes no correction).
* 95 % Wilson intervals; paired comparisons with the exact McNemar test on the 108 pooled
  plates, Holm-corrected.
* Timing: per-frame wall time after decoding/degradation. YOLO-FPS = 1 / mean time of the
  detection + tracking call (includes GMC when enabled); E2E-FPS = 1 / mean total time per
  frame; both averaged over the four videos.

## Installation

Python 3.10, NVIDIA GPU with CUDA. PaddlePaddle 2.x (CUDA 11.8) and PyTorch (CUDA 12.x)
use conflicting CUDA DLLs on Windows, so they live in **two conda environments**; the
main script starts PaddleOCR in a worker process with the second environment's Python.

```bash
# 1) main environment: YOLO, tracker, EasyOCR, analysis
conda create -n alpr python=3.10 -y && conda activate alpr
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pytest -q                     # unit tests (no GPU, no videos needed)

# 2) PaddleOCR environment
conda create -n alpr-paddle python=3.10 -y && conda activate alpr-paddle
conda install -c conda-forge cudatoolkit=11.8 cudnn=8.9 -y
python -m pip install paddlepaddle-gpu==2.6.2 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/
pip install paddleocr==2.9.1 "numpy<2" pyyaml opencv-python
python -c "import paddle; paddle.utils.run_check()"
```

Then tell the main script where the second environment's interpreter is, either with an
environment variable (Windows: `set ALPR_PADDLE_PYTHON=C:\Users\<user>\anaconda3\envs\alpr-paddle\python.exe`)
or via `pipeline.paddle_python` in `configs/experiments.yaml`, and run everything from the
`alpr` environment. On Linux a single environment usually works (`paddle_python: null`).

**Tested with** (as recorded in every run's `meta.json`): Windows 11, Lenovo LOQ 15IRX9
(Intel Core i7-13650HX, 32 GB RAM, RTX 4060 Laptop GPU 8 GB), Python 3.10.14,
torch 2.5.1+cu121, ultralytics 8.4.48, easyocr 1.7.2, lap 0.5.14, opencv 4.11.0,
numpy 1.26.4; PaddleOCR worker: paddleocr 2.9.1, paddlepaddle-gpu 2.6.2 (cu118),
PP-OCRv3 models.

## Reproducing the paper

```bash
python scripts/extract_training_logs.py weights results/training      # Table 2, Fig. 3
python scripts/verify_videos.py                                        # check the clips
python scripts/run_experiments.py --exp baseline                       # 24 runs (BoT-SORT with GMC)
python scripts/run_experiments.py --exp stress resolution              # Table 7, Sect. 4.5
python scripts/analyze.py --runs runs_main                             # results/tables/

# tracker ablation (Table 5, Fig. 5)
python scripts/run_experiments.py --exp baseline --tracker configs/trackers/botsort_nogmc.yaml --runs-dir runs_trk_nogmc
python scripts/run_experiments.py --exp baseline --tracker bytetrack.yaml --runs-dir runs_trk_bytetrack
python scripts/compare_trackers.py --set "BoT-SORT (GMC)=runs_main" --set "BoT-SORT (no GMC)=runs_trk_nogmc" --set "ByteTrack=runs_trk_bytetrack"
python scripts/make_figures.py                                         # results/figures/
```

Runs are resumable (finished runs are skipped). All settings are in
`configs/experiments.yaml` (YOLO confidence 0.50, imgsz 640, BoT-SORT, PaddleOCR PP-OCRv3,
10 readings per track, seed 0 for the synthetic degradations). The balanced-power-mode
check repeated the baseline with `--runs-dir runs_balanced` after switching the laptop's
power mode.

## Released results

| Path | Content |
|---|---|
| `results/training/` | per-epoch logs and summary extracted from the checkpoints |
| `results/tables/main/` | all tables of the main runs (`summary.md` collects them) |
| `results/tables/tracker_ablation.csv` | Table 5: recall, precision, timing, crop geometry, McNemar/Holm |
| `results/logs/<run set>/<model>/<video>/<condition>__<filter>/` | `frames.csv` (per-frame timing), `gpu.csv`, `meta.json` for all 200 runs |

`reads.csv` (every OCR reading) contains plate strings and is therefore **not public**;
see below.
With the restricted files in place, the tables can be recomputed from the released logs
without re-running the videos: `python scripts/analyze.py --runs results/logs/runs_main`.

**Code version.** Every `meta.json` records a SHA-256 over `src/alpr_tr/*.py`. All 200
runs of the paper were produced with `90d6f377…`. The released sources differ from that
version only in two comment lines of `src/alpr_tr/plate.py`, where a real plate example was
replaced by a synthetic one (KVKK); runs made with the release therefore record
`c7135fa6…`. The executable code is identical.

## Personal data (KVKK)

Licence plates are personal data under the Turkish Personal Data Protection Law (KVKK).
No real plate string appears in this repository; examples and unit tests use synthetic
plates. The ground-truth lists (`data/ground_truth/V1–V4.txt`) and the per-reading OCR logs
(`reads.csv`) are deposited as restricted-access files in the Zenodo record and are shared
with researchers on request for reproduction purposes. Without them, the code, the
timing results and the unit tests that do not need ground truth still run.

## Changes with respect to the thesis code (v5.1)

See [`AUDIT.md`](AUDIT.md). In short: no ground truth inside the pipeline (no GT-preferring
vote, no GT-triggered early stop), a corrected minimum-edit TR Legalization step, the tracker
set explicitly, seeded degradations, a crop-size cap, and complete per-frame and per-reading
logs.

## Licence and citation

Code: AGPL-3.0 (as Ultralytics). Weights: derived from Ultralytics models (AGPL-3.0) and
the Roboflow Universe dataset (see its licence). Videos: property of their uploaders, not
redistributed. Please cite the paper and the Zenodo record (`CITATION.cff`).

Repository: https://github.com/kevserfidanci/alpr-tr-benchmark-
