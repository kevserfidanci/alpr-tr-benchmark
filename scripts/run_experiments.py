#!/usr/bin/env python3
"""Run the experiments defined in configs/experiments.yaml.

    python scripts/run_experiments.py --exp baseline            # Tables 7, 9-11
    python scripts/run_experiments.py --exp stress resolution
    python scripts/run_experiments.py --exp baseline --models YOLOv9t --videos V2

Each run writes runs/<model>/<video>/<condition>__<filter>/{reads,frames}.csv and
meta.json. Finished runs (meta.json present) are skipped, so the script can be resumed.
"""
import argparse
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from alpr_tr import gpu  # noqa: E402
from alpr_tr.ocr import EasyEngine, PaddleEngine  # noqa: E402
from alpr_tr.pipeline import RunConfig, run  # noqa: E402


def expand(sel, allv):
    return list(allv) if sel == "all" else list(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "experiments.yaml"))
    ap.add_argument("--exp", nargs="+", default=["baseline"])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--cpu", action="store_true", help="run OCR on CPU")
    ap.add_argument("--engines", nargs="+", default=["easy", "paddle"],
                    help="OCR engines to run (the paper uses both)")
    ap.add_argument("--max-frames", type=int, default=None, help="smoke test only")
    ap.add_argument("--runs-dir", default=None, help="override runs_dir from the config")
    ap.add_argument("--tracker", default=None, help="diagnostics: override tracker yaml")
    ap.add_argument("--max-reads", type=int, default=None, help="diagnostics: override reads/track")
    ap.add_argument("--paddle-ocr-version", default=None,
                    help="diagnostics: PaddleOCR model generation, e.g. PP-OCRv3 or PP-OCRv4")
    ap.add_argument("--label", default=None,
                    help="free-text note stored in meta.json, e.g. the laptop power mode")
    ap.add_argument("--cool-to", type=float, default=None,
                    help="wait until the GPU is at or below this temperature (C) before each run")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    P = cfg["pipeline"]

    jobs = []
    for e in a.exp:
        ex = cfg["experiments"][e]
        for m in expand(ex["models"], cfg["models"]):
            for v in expand(ex["videos"], cfg["videos"]):
                for c in ex["conditions"]:
                    for f in ex["filters"]:
                        if a.models and m not in a.models or a.videos and v not in a.videos:
                            continue
                        jobs.append((m, v, c, str(f)))
    jobs = list(dict.fromkeys(jobs))
    print(f"{len(jobs)} runs")

    paddle = (PaddleEngine(gpu=not a.cpu, conf_threshold=P["paddle_conf"],
                           python=os.environ.get("ALPR_PADDLE_PYTHON") or P.get("paddle_python"),
                           mem_limit_mb=P.get("paddle_gpu_mem_mb", 2048),
                           ocr_version=a.paddle_ocr_version or P.get("paddle_ocr_version"))
              if "paddle" in a.engines else None)
    if paddle is not None:
        print(f"PaddleOCR worker: {paddle.info.get('executable')} | paddleocr "
              f"{paddle.info.get('paddleocr')} | cuDNN found: {paddle.info.get('cudnn64_8.dll')}",
              flush=True)
    cool_to = a.cool_to if a.cool_to is not None else P.get("cool_to_c")
    easy = EasyEngine(gpu=not a.cpu) if "easy" in a.engines else None
    runs_dir = a.runs_dir or os.path.join(ROOT, cfg["runs_dir"])
    for i, (m, v, c, f) in enumerate(jobs, 1):
        out = os.path.join(runs_dir, m, v, f"{c}__{f}")
        if os.path.exists(os.path.join(out, "meta.json")) and not a.max_frames:
            print(f"[{i}/{len(jobs)}] skip {m} {v} {c} {f}")
            continue
        # identical starting conditions for every run: fresh Paddle worker, empty
        # PyTorch cache, optionally a cooled-down GPU
        if paddle is not None:
            paddle.restart()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        if cool_to and not a.cpu:
            gpu.wait_cool(cool_to)
        rc = RunConfig(video=os.path.join(ROOT, cfg["videos_dir"], cfg["videos"][v]),
                       weights=os.path.join(ROOT, cfg["weights_dir"], cfg["models"][m]),
                       condition=c, filter_mode=f, yolo_conf=P["yolo_conf"],
                       imgsz=P["imgsz"], tracker=a.tracker or P["tracker"],
                       max_reads=a.max_reads or P["max_reads"],
                       pad_x=P["pad_x"], pad_y=P["pad_y"], paddle_conf=P["paddle_conf"],
                       seed=cfg["seed"], device="cpu" if a.cpu else P["device"],
                       max_frames=a.max_frames)
        meta = run(rc, out, easy=easy, paddle=paddle)
        if a.label:
            import json
            meta["label"] = a.label
            with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
        print(f"[{i}/{len(jobs)}] {m} {v} {c} {f}: {meta['frames']} frames, "
              f"{meta['wall_time_s']} s", flush=True)
    if paddle is not None:
        paddle.close()


if __name__ == "__main__":
    main()   # the __main__ guard is required: PaddleOCR runs in a spawned process
