"""End-to-end video run: degradation -> YOLO + tracker -> crop -> pre-processing -> OCR.

The pipeline never sees ground truth. For every tracked plate it performs OCR on the
first ``max_reads`` frames in which the track appears (10 by default) and logs every
reading; voting, TR Legalization and scoring are applied afterwards by ``analyze``.

Timing (per frame, ``time.perf_counter``): starts after the frame is decoded and the
synthetic degradation has been applied, and covers detection + tracking, cropping,
pre-processing and both OCR engines (run sequentially).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from . import degrade, enhance, gpu


@dataclass
class RunConfig:
    video: str
    weights: str
    condition: str = "G1_clear"
    filter_mode: str = "off"           # "off" | "on"
    yolo_conf: float = 0.50
    imgsz: int = 640
    tracker: str = "bytetrack.yaml"
    max_reads: int = 10
    pad_x: float = 0.05
    pad_y: float = 0.10
    paddle_conf: float = 0.60
    seed: int = 0
    device: str | None = None          # e.g. "0" or "cpu"; None = Ultralytics default
    max_frames: int | None = None      # for smoke tests only
    gpu_log_every: int = 250           # nvidia-smi sample every N frames (outside timing)


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def code_fingerprint() -> str:
    """SHA-256 over the package sources, so every run records which code produced it."""
    import glob as _glob
    h = hashlib.sha256()
    for f in sorted(_glob.glob(os.path.join(os.path.dirname(__file__), "*.py"))):
        h.update(os.path.basename(f).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def environment() -> dict:
    """Library versions of the main process. Packages are looked up with
    importlib.metadata, i.e. without importing them (importing paddle next to torch fails
    on Windows). PaddleOCR versions come from its worker process, see PaddleEngine.info."""
    from importlib import metadata
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "opencv": cv2.__version__, "numpy": np.__version__}
    for mod in ("ultralytics", "torch", "easyocr", "lap"):
        try:
            env[mod] = metadata.version(mod)
        except Exception:  # noqa: BLE001
            env[mod] = None
    try:
        import torch
        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    return env


def run(cfg: RunConfig, out_dir: str, easy=None, paddle=None) -> dict:
    """Process one video; writes reads.csv, frames.csv and meta.json to out_dir."""
    from ultralytics import YOLO

    os.makedirs(out_dir, exist_ok=True)
    model = YOLO(cfg.weights)
    cap = cv2.VideoCapture(cfg.video)
    if not cap.isOpened():
        raise FileNotFoundError(cfg.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    kind, sev = degrade.CONDITIONS[cfg.condition]

    gpu_f = open(os.path.join(out_dir, "gpu.csv"), "w", newline="", encoding="utf-8")
    gw = csv.writer(gpu_f)
    gw.writerow(["frame"] + gpu.FIELDS)

    def log_gpu(i):
        q = gpu.query()
        if q:
            gw.writerow([i] + [q.get(k, "") for k in gpu.FIELDS])
        return q

    gpu_start = log_gpu(0)
    reads_f = open(os.path.join(out_dir, "reads.csv"), "w", newline="", encoding="utf-8")
    frames_f = open(os.path.join(out_dir, "frames.csv"), "w", newline="", encoding="utf-8")
    rw, fw = csv.writer(reads_f), csv.writer(frames_f)
    rw.writerow(["frame", "track_id", "read_no", "x1", "y1", "x2", "y2", "area", "det_conf",
                 "easy_text", "paddle_text", "t_filter", "t_easy", "t_paddle"])
    fw.writerow(["frame", "n_boxes", "n_ocr", "t_det", "t_total"])

    n_reads: dict[int, int] = {}
    frame_idx = 0
    t_start = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (cfg.max_frames and frame_idx >= cfg.max_frames):
                break
            frame_idx += 1
            if cfg.gpu_log_every and frame_idx % cfg.gpu_log_every == 0:
                log_gpu(frame_idx)
            rng = np.random.default_rng([cfg.seed, frame_idx])
            frame = degrade.apply(frame, cfg.condition, rng)
            det_in = degrade.downscale(frame, sev)[0] if kind == "res" else frame

            t0 = time.perf_counter()
            res = model.track(det_in, persist=True, verbose=False, conf=cfg.yolo_conf,
                              imgsz=cfg.imgsz, tracker=cfg.tracker, device=cfg.device)
            boxes = res[0].boxes
            if boxes is None or boxes.id is None:
                xyxy, ids, confs = np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
            else:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
            t_det = time.perf_counter() - t0

            n_ocr = 0
            H, W = det_in.shape[:2]
            for (x1, y1, x2, y2), tid, dc in zip(xyxy, ids, confs):
                tid = int(tid)
                k = n_reads.get(tid, 0)
                if k >= cfg.max_reads:
                    continue
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                area = (x2 - x1) * (y2 - y1)
                px, py = int((x2 - x1) * cfg.pad_x), int((y2 - y1) * cfg.pad_y)
                x1, y1 = max(0, x1 - px), max(0, y1 - py)
                x2, y2 = min(W, x2 + px), min(H, y2 + py)
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = det_in[y1:y2, x1:x2]
                tf = time.perf_counter()
                img = enhance.enhance(crop, cfg.condition, cfg.filter_mode)
                t_filter = time.perf_counter() - tf
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
                te = time.perf_counter()
                e_txt = easy.read(img) if easy else ""
                t_easy = time.perf_counter() - te
                tp = time.perf_counter()
                p_txt = paddle.read(img) if paddle else ""
                t_paddle = time.perf_counter() - tp
                n_reads[tid] = k + 1
                n_ocr += 1
                rw.writerow([frame_idx, tid, k + 1, x1, y1, x2, y2, area, f"{dc:.4f}",
                             e_txt, p_txt, f"{t_filter:.6f}", f"{t_easy:.6f}",
                             f"{t_paddle:.6f}"])
            t_total = time.perf_counter() - t0
            fw.writerow([frame_idx, len(ids), n_ocr, f"{t_det:.6f}", f"{t_total:.6f}"])
    finally:
        gpu_end = log_gpu(frame_idx)
        cap.release()
        reads_f.close()
        frames_f.close()
        gpu_f.close()

    meta = {"config": asdict(cfg), "code_sha256": code_fingerprint(),
            "frames": frame_idx, "source_fps": src_fps,
            "video_sha256": sha256(cfg.video), "weights_sha256": sha256(cfg.weights),
            "wall_time_s": round(time.time() - t_start, 2), "environment": environment(),
            "engines": {"easyocr": easy is not None, "paddleocr": paddle is not None},
            "paddle_worker": getattr(paddle, "info", None),
            "gpu_start": gpu_start, "gpu_end": gpu_end}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta
