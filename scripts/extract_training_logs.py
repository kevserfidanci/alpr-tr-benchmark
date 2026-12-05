#!/usr/bin/env python3
"""Recover training arguments and per-epoch results from Ultralytics checkpoints.

Checkpoints are read with ``pickletools`` (opcode walk) instead of ``torch.load``, so no
code inside the file is executed and torch is not needed.

Usage:  python scripts/extract_training_logs.py weights results/training
Writes  <model>_epochs.csv for each checkpoint and training_summary.csv (Table 6).
"""
import csv
import os
import pickletools
import sys
import zipfile

SKIP = {"BINPUT", "LONG_BINPUT", "BINGET", "LONG_BINGET", "MEMOIZE", "PROTO", "FRAME"}
ARGS = ["model", "data", "epochs", "batch", "imgsz", "device", "optimizer", "lr0", "seed",
        "patience", "close_mosaic", "name"]
STOP = {"date", "version", "license", "docs"}


def constants(path):
    z = zipfile.ZipFile(path)
    name = next(n for n in z.namelist() if n.endswith("data.pkl"))
    return [(op.name, arg) for op, arg, _ in pickletools.genops(z.read(name))
            if op.name not in SKIP]


def parse(path):
    c = constants(path)
    vals = [a for _, a in c]
    info = {"file": os.path.basename(path)}
    for k in ("date", "version"):
        if k in vals:
            info[k] = vals[vals.index(k) + 1]
    # train_args: first occurrence of each key followed by a scalar (None is an opcode
    # without argument, so a missing value shows up as the next key)
    # The train_args dict is the block whose "data" key points to a *.yaml file.
    ta = next((i for i in range(len(vals) - 1) if vals[i] == "data"
               and isinstance(vals[i + 1], str) and vals[i + 1].endswith(".yaml")), None)
    if ta is not None:
        ta = max(0, ta - 4)
        keyset = set(ARGS) | {"workers", "time", "cache", "save_period", "exist_ok",
                              "pretrained", "verbose", "deterministic", "single_cls"}
        for k in ARGS:
            for i in range(ta, min(len(vals) - 1, ta + 400)):
                if vals[i] == k:
                    nxt = vals[i + 1]
                    # a missing value (None) leaves the next key directly after this one
                    info[k] = None if isinstance(nxt, str) and nxt in keyset else nxt
                    break
    epochs = {}
    if "train_results" in vals:
        cur = None
        for v in vals[len(vals) - 1 - vals[::-1].index("train_results") + 1:]:
            if isinstance(v, str):
                if v in STOP or v == "git":
                    break
                cur = v
                epochs[cur] = []
            elif cur is not None and isinstance(v, (int, float)) and not isinstance(v, bool):
                epochs[cur].append(v)
    return info, epochs


def main(wdir, out):
    os.makedirs(out, exist_ok=True)
    rows = []
    for f in sorted(os.listdir(wdir)):
        if not f.endswith(".pt"):
            continue
        info, ep = parse(os.path.join(wdir, f))
        stem = f[:-3]
        if ep:
            keys = list(ep)
            n = len(ep["epoch"])
            with open(os.path.join(out, f"{stem}_epochs.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(keys)
                for i in range(n):
                    w.writerow([ep[k][i] if i < len(ep[k]) else "" for k in keys])
            m = "metrics/mAP50-95(B)"
            best = max(range(n), key=lambda i: ep[m][i])
            info.update({
                "epochs_completed": n,
                "best_epoch": ep["epoch"][best],
                "precision": round(ep["metrics/precision(B)"][best], 5),
                "recall": round(ep["metrics/recall(B)"][best], 5),
                "mAP50": round(ep["metrics/mAP50(B)"][best], 5),
                "mAP50_95": round(ep[m][best], 5),
                "train_time_h": round(ep["time"][-1] / 3600, 3),
            })
        rows.append(info)
    keys = ["file", "model", "data", "epochs", "epochs_completed", "best_epoch", "batch",
            "imgsz", "device", "optimizer", "lr0", "seed", "precision", "recall", "mAP50",
            "mAP50_95", "train_time_h", "date", "version", "name"]
    with open(os.path.join(out, "training_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: r.get(k) for k in keys})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "weights",
         sys.argv[2] if len(sys.argv) > 2 else "results/training")
