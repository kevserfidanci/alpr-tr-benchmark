#!/usr/bin/env python3
"""Check the test videos against data/videos.csv (resolution, frame count, SHA-256).

    python scripts/verify_videos.py            # check
    python scripts/verify_videos.py --record   # write the SHA-256 of the local files
"""
import argparse
import csv
import hashlib
import os

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "data", "videos.csv")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def count_frames(path):
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.grab():
        n += 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, w, h, fps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", default=os.path.join(ROOT, "videos"))
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    ok = True
    for r in rows:
        p = os.path.join(a.videos_dir, r["filename"])
        if not os.path.exists(p):
            print(f"{r['id']}: MISSING {p}"); ok = False; continue
        n, w, h, fps = count_frames(p)
        digest = sha256(p)
        exp = (int(r["frames"]), int(r["width"]), int(r["height"]))
        status = "OK" if (n, w, h) == exp else f"MISMATCH expected {exp}"
        if r["sha256"] and r["sha256"] != digest:
            status += " SHA-256 differs"
        print(f"{r['id']}: {n} frames {w}x{h} @ {fps:.2f} fps  sha256={digest[:16]}…  {status}")
        ok &= status == "OK"
        if a.record:
            r["sha256"] = digest
    if a.record:
        with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader(); w.writerows(rows)
        print("SHA-256 written to", MANIFEST)
    raise SystemExit(0 if ok else 1)
