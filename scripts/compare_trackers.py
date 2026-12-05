#!/usr/bin/env python3
"""Tracker ablation (Table 5, Fig. 5 of the paper).

    python scripts/compare_trackers.py \
        --set "BoT-SORT (GMC)=runs_main" \
        --set "BoT-SORT (no GMC)=runs_trk_nogmc" \
        --set "ByteTrack=runs_trk_bytetrack" \
        [--gt data/ground_truth] [--out results/tables/tracker_ablation.csv]

Each run set holds the G1/F-off baseline runs of the six detectors on V1-V4, produced
with run_experiments.py --exp baseline and the matching --tracker / --runs-dir options.
The first set is the reference for the paired McNemar tests (Holm-corrected over the
six models). Without ground truth (restricted, KVKK) only the timing columns are written.
Crop-geometry statistics (box width, aspect ratio, short readings) need reads.csv.
"""
import argparse
import csv
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from alpr_tr.analysis import discover_runs, frame_timing, load_gt, precision, score_run  # noqa
from alpr_tr.metrics import mcnemar_exact, wilson  # noqa: E402

MODELS = ["YOLOv8n", "YOLOv9t", "YOLOv10n", "YOLO11n", "YOLOv12n", "YOLO26n"]


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run = [0.0] * len(pvals), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - r) * pvals[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help='"label=runs_dir"')
    ap.add_argument("--gt", default=os.path.join(ROOT, "data", "ground_truth"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "tracker_ablation.csv"))
    a = ap.parse_args()
    sets = [s.split("=", 1) for s in a.set]
    gt = {}
    for v in ["V1", "V2", "V3", "V4"]:
        p = os.path.join(a.gt, f"{v}.txt")
        if os.path.exists(p):
            gt[v] = load_gt(p)
    universe = [(v, g) for v in gt for g in gt[v]]
    n = len(universe)

    res = {}
    for label, root in sets:
        root = root if os.path.isabs(root) else os.path.join(ROOT, root)
        for r in discover_runs(root):
            if r["condition"] != "G1_clear" or r["filter"] != "off" or r["model"] not in MODELS:
                continue
            d = res.setdefault((label, r["model"]), dict(hits=set(), anyraw=set(), ptp=0, pn=0,
                                                         fr=0, tdet=0.0, ttot=0.0, fps=[], yfps=[],
                                                         w=[], ar=[], short=0, nread=0))
            ft = frame_timing(os.path.join(r["dir"], "frames.csv"))
            d["fr"] += ft["frames"]
            d["tdet"] += ft["t_det_ms"] * ft["frames"]
            d["ttot"] += ft["t_total_ms"] * ft["frames"]
            d["fps"].append(ft["e2e_fps"])
            d["yfps"].append(ft["yolo_fps"])
            reads = os.path.join(r["dir"], "reads.csv")
            if os.path.exists(reads):
                with open(reads, encoding="utf-8") as f:
                    for x in csv.DictReader(f):
                        w, h = int(x["x2"]) - int(x["x1"]), int(x["y2"]) - int(x["y1"])
                        d["w"].append(w)
                        if h:
                            d["ar"].append(w / h)
                        t = re.sub("[^0-9A-Z]", "", x["paddle_text"].upper())
                        if t:
                            d["nread"] += 1
                            d["short"] += len(t) <= 6
                if r["video"] in gt:
                    s = score_run(reads, gt[r["video"]])
                    d["hits"] |= {(r["video"], p) for p in s.hits_voted[("paddle", "tr")]}
                    d["anyraw"] |= {(r["video"], p) for p in s.hits_any[("paddle", "raw")]}
                    tp, pn = precision(s.finals[("paddle", "tr")], set(gt[r["video"]]))
                    d["ptp"] += tp
                    d["pn"] += pn

    ref = sets[0][0]
    rows = []
    for label, _ in sets:
        pv = []
        for m in MODELS:
            if (label, m) not in res:
                continue
            d, b = res[(label, m)], res.get((ref, m))
            row = {"tracker": label, "model": m,
                   "det_track_ms": round(d["tdet"] / d["fr"], 2),
                   "total_ms": round(d["ttot"] / d["fr"], 2),
                   "yolo_fps": round(st.mean(d["yfps"]), 1),
                   "e2e_fps": round(st.mean(d["fps"]), 1),
                   "e2e_fps_min": round(min(d["fps"]), 1)}
            if d["w"]:
                row.update(mean_box_width=round(st.mean(d["w"]), 1),
                           mean_aspect=round(st.mean(d["ar"]), 3),
                           share_short_reads=round(d["short"] / max(1, d["nread"]), 4))
            if n:
                k = len(d["hits"])
                lo, hi = wilson(k, n)
                row.update(voted_tp=k, voted_recall=round(k / n, 4), ci_lo=round(lo, 4),
                           ci_hi=round(hi, 4), anyraw_recall=round(len(d["anyraw"]) / n, 4),
                           voted_precision=round(d["ptp"] / d["pn"], 4) if d["pn"] else "")
                if label != ref and b:
                    mc = mcnemar_exact([u in d["hits"] for u in universe],
                                       [u in b["hits"] for u in universe])
                    row.update(only_this=mc["a_only"], only_ref=mc["b_only"], p=round(mc["p_value"], 5))
                    pv.append(mc["p_value"])
            rows.append(row)
        if pv:
            adj = holm(pv)
            for row, q in zip([r for r in rows if r["tracker"] == label], adj):
                row["p_holm"] = round(q, 5)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
