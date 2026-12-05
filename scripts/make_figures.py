#!/usr/bin/env python3
"""Figures 3-5 of the paper.

    python scripts/make_figures.py [--out results/figures]

fig_val.png      validation metrics and curves (results/training/)
fig_recall.png   voted recall per video (needs the restricted ground truth and reads.csv)
fig_tracker.png  tracker ablation (results/tables/tracker_ablation.csv)
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888",
                     "xtick.color": "#444", "ytick.color": "#444"})
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
M = [("YOLOv8n", "y8"), ("YOLOv9t", "y9"), ("YOLOv10n", "y10"), ("YOLO11n", "y11"),
     ("YOLOv12n", "y12"), ("YOLO26n", "y26")]
SHORT = {"YOLOv8n": "v8n", "YOLOv9t": "v9t", "YOLOv10n": "v10n", "YOLO11n": "11n",
         "YOLOv12n": "v12n", "YOLO26n": "26n"}


def fig_val(out):
    tr = os.path.join(ROOT, "results", "training")
    S = {r["file"].split("_")[0]: r for r in csv.DictReader(open(os.path.join(tr, "training_summary.csv")))}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    mets = [("precision", "P"), ("recall", "R"), ("mAP50", "mAP\n@0.5"), ("mAP50_95", "mAP\n@0.5:0.95")]
    w = 0.13
    for i, ((name, f), c) in enumerate(zip(M, C)):
        ax[0].bar([j + (i - 2.5) * w for j in range(4)], [float(S[f][k]) for k, _ in mets],
                  width=w - 0.015, color=c, label=name, edgecolor="white", linewidth=0.4)
        r = list(csv.DictReader(open(os.path.join(tr, f"{f}_b16_best_epochs.csv"))))
        e = [int(float(x["epoch"])) for x in r]
        ax[1].plot(e, [float(x["metrics/mAP50-95(B)"]) for x in r], color=c, lw=1.4)
        ax[2].plot(e, [float(x["val/box_loss"]) for x in r], color=c, lw=1.4)
    ax[0].set_xticks(range(4))
    ax[0].set_xticklabels([l for _, l in mets])
    ax[0].set_ylim(0, 1.0)
    ax[0].set_title("(a) Validation metrics (best epoch)", fontsize=8.5, loc="left")
    ax[1].set_title("(b) Validation mAP@0.5:0.95", fontsize=8.5, loc="left")
    ax[2].set_title("(c) Validation box loss", fontsize=8.5, loc="left")
    for a in ax[1:]:
        a.set_xlabel("Epoch")
        a.set_xticks([1, 5, 10, 15, 20])
    for a in ax:
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(out, "fig_val.png"), dpi=300)


def fig_recall(out, runs, gt_dir):
    from alpr_tr.analysis import load_gt, score_run
    vids = ["V1", "V2", "V3", "V4"]
    if not all(os.path.exists(os.path.join(gt_dir, f"{v}.txt")) for v in vids):
        print("fig_recall skipped: restricted ground truth not found")
        return
    gt = {v: load_gt(os.path.join(gt_dir, f"{v}.txt")) for v in vids}
    R = {}
    for name, _ in M:
        tp = [len(score_run(os.path.join(runs, name, v, "G1_clear__off", "reads.csv"), gt[v])
                  .hits_voted[("paddle", "tr")]) for v in vids]
        R[name] = [100 * t / len(gt[v]) for t, v in zip(tp, vids)] + [100 * sum(tp) / sum(len(g) for g in gt.values())]
    plt.rcParams["font.size"] = 7.5
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w = 0.13
    for i, ((n, _), c) in enumerate(zip(M, C)):
        ax.bar([k + (i - 2.5) * w for k in range(5)], R[n], width=w - 0.02, color=c, label=n,
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"{v} ({len(gt[v])})" for v in vids] + [f"Pooled\n({sum(len(g) for g in gt.values())})"])
    ax.set_ylabel("Voted plate recall (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper right", handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_recall.png"), dpi=300)
    plt.rcParams["font.size"] = 8.5


def fig_tracker(out, table):
    R = list(csv.DictReader(open(table)))
    if "voted_recall" not in R[0]:
        print("fig_tracker skipped: table has no recall columns")
        return
    T = [("BoT-SORT (GMC)", "#257de0", "o"), ("BoT-SORT (no GMC)", "#00b894", "s"), ("ByteTrack", "#f47230", "^")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.15]})
    off = {("BoT-SORT (no GMC)", "YOLO11n"): (-14, -9), ("BoT-SORT (GMC)", "YOLOv9t"): (-16, -9),
           ("BoT-SORT (GMC)", "YOLOv12n"): (4, 1), ("BoT-SORT (GMC)", "YOLO11n"): (4, -6)}
    for tk, c, mk in T:
        rr = [r for r in R if r["tracker"] == tk]
        ax[0].scatter([float(r["e2e_fps"]) for r in rr], [100 * float(r["voted_recall"]) for r in rr],
                      c=c, marker=mk, s=34, label=tk, edgecolors="white", linewidths=0.8, zorder=3)
        for r in rr:
            ax[0].annotate(SHORT[r["model"]], (float(r["e2e_fps"]), 100 * float(r["voted_recall"])),
                           xytext=off.get((tk, r["model"]), (3, 2)), textcoords="offset points",
                           fontsize=6.5, color="#444")
    ax[0].axvline(30, color="#999", lw=0.8, ls="--")
    ax[0].text(30.8, 37.5, "30 FPS", fontsize=7, color="#666")
    ax[0].set_xlabel("End-to-end throughput (FPS)")
    ax[0].set_ylabel("Voted plate recall (%)")
    ax[0].set_ylim(36, 64)
    ax[0].set_xlim(15, 80)
    ax[0].grid(color="#e6e6e6", lw=0.6)
    ax[0].set_axisbelow(True)
    ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.55, 1.0))
    ax[0].set_title("(a) Accuracy vs. throughput", fontsize=9, loc="left")
    models = list(SHORT)
    w = 0.38
    for j, (tk, c) in enumerate([("BoT-SORT (GMC)", "#257de0"), ("BoT-SORT (no GMC)", "#00b894")]):
        d = {r["model"]: r for r in R if r["tracker"] == tk}
        det = [float(d[m]["det_track_ms"]) for m in models]
        rest = [float(d[m]["total_ms"]) - float(d[m]["det_track_ms"]) for m in models]
        xs = [k + (j - 0.5) * w for k in range(len(models))]
        ax[1].bar(xs, det, width=w - 0.04, color=c, edgecolor="white", linewidth=0.6,
                  label=f"{tk}: detection + tracking")
        ax[1].bar(xs, rest, bottom=det, width=w - 0.04, color=c, alpha=0.35, edgecolor="white",
                  linewidth=0.6, label=f"{tk}: crop, OCR, vote")
    ax[1].set_xticks(range(len(models)))
    ax[1].set_xticklabels([SHORT[m] for m in models])
    ax[1].set_ylabel("Mean time per frame (ms)")
    ax[1].grid(axis="y", color="#e6e6e6", lw=0.6)
    ax[1].set_axisbelow(True)
    ax[1].legend(frameon=False, fontsize=6.5, loc="upper right")
    ax[1].set_title("(b) Per-frame latency breakdown", fontsize=9, loc="left")
    ax[1].set_ylim(0, 62)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_tracker.png"), dpi=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs_main"))
    ap.add_argument("--gt", default=os.path.join(ROOT, "data", "ground_truth"))
    ap.add_argument("--tracker-table", default=os.path.join(ROOT, "results", "tables", "tracker_ablation.csv"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_val(a.out)
    fig_recall(a.out, a.runs, a.gt)
    fig_tracker(a.out, a.tracker_table)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
