"""Scoring of pipeline logs against ground truth.

Definitions (all per run = model x video x condition x filter, per OCR engine):

reading string   raw : normalize(extract_plate_text(ocr_text)), kept if >= 4 characters
                 tr  : legalize(raw) if it returns a plate, otherwise raw
any-read recall  |{g in GT : some reading of some track equals g}| / |GT|
voted recall     |{g in GT : the majority vote of some track equals g}| / |GT|
                 (vote over the <= 10 readings of the track, ties -> earliest; GT-blind)
voted precision  distinct voted strings (5-10 chars) that are in GT / all distinct voted
                 strings (5-10 chars)
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .metrics import convergence_index, levenshtein, substitutions, vote, wilson
from .plate import extract_plate_text, legalize, normalize

ENGINES = ("paddle", "easy")
CHANNELS = ("raw", "tr")


def load_gt(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [normalize(l) for l in f if l.strip() and not l.startswith("#")]


def reading_strings(text: str) -> tuple[str, str]:
    raw = normalize(extract_plate_text(text))
    if len(raw) < 4:
        raw = ""
    tr = normalize(legalize(raw)) if raw else ""
    return raw, (tr or raw)


@dataclass
class RunScore:
    hits_any: dict = field(default_factory=dict)      # (engine, channel) -> set(GT)
    hits_voted: dict = field(default_factory=dict)
    finals: dict = field(default_factory=dict)        # (engine, channel) -> {tid: str}
    conv: dict = field(default_factory=dict)          # (engine, channel) -> [k per track]
    raw_reads: dict = field(default_factory=dict)     # engine -> [raw strings]


def score_run(reads_csv: str, gt: list[str]) -> RunScore:
    gts = set(gt)
    per_track = defaultdict(list)
    with open(reads_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            per_track[int(r["track_id"])].append(r)
    s = RunScore()
    for eng in ENGINES:
        cands = {c: defaultdict(list) for c in CHANNELS}
        raws = []
        for tid, rows in per_track.items():
            rows.sort(key=lambda r: int(r["read_no"]))
            for r in rows:
                raw, tr = reading_strings(r[f"{eng}_text"])
                cands["raw"][tid].append(raw)
                cands["tr"][tid].append(tr)
                if raw:
                    raws.append(raw)
        s.raw_reads[eng] = raws
        for ch in CHANNELS:
            allr = {x for lst in cands[ch].values() for x in lst if x}
            s.hits_any[(eng, ch)] = allr & gts
            finals = {tid: vote(lst) for tid, lst in cands[ch].items()}
            finals = {t: v for t, v in finals.items() if v}
            s.finals[(eng, ch)] = finals
            s.hits_voted[(eng, ch)] = set(finals.values()) & gts
            s.conv[(eng, ch)] = [convergence_index(cands[ch][t]) for t, v in finals.items()
                                 if v in gts]
    return s


def precision(finals: dict, gts: set) -> tuple[int, int]:
    d = {v for v in finals.values() if 5 <= len(v) <= 10}
    return len(d & gts), len(d)


def discover_runs(root: str) -> list[dict]:
    """runs/<model>/<video>/<condition>__<filter>/{reads.csv,frames.csv,meta.json}"""
    out = []
    for meta in sorted(glob.glob(os.path.join(root, "*", "*", "*", "meta.json"))):
        d = os.path.dirname(meta)
        model = os.path.basename(os.path.dirname(os.path.dirname(d)))
        video = os.path.basename(os.path.dirname(d))
        cond, filt = os.path.basename(d).split("__")
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
        out.append({"dir": d, "model": model, "video": video, "condition": cond,
                    "filter": filt, "meta": m})
    return out


def frame_timing(frames_csv: str) -> dict:
    td, tt = [], []
    with open(frames_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            td.append(float(r["t_det"]))
            tt.append(float(r["t_total"]))
    n = len(tt)
    md, mt = sum(td) / n, sum(tt) / n
    return {"frames": n, "t_det_ms": 1000 * md, "t_total_ms": 1000 * mt,
            "yolo_fps": 1 / md, "e2e_fps": 1 / mt}


def char_confusions(raw_reads: list[str], gt: list[str], max_lev: int = 2) -> Counter:
    """Substitutions (gt_char, ocr_char) in raw readings within Levenshtein <= max_lev of
    their nearest GT plate (exact matches contribute nothing)."""
    c = Counter()
    for r in raw_reads:
        best = min(gt, key=lambda g: levenshtein(r, g))
        d = levenshtein(r, best)
        if 0 < d <= max_lev:
            c.update(substitutions(best, r))
    return c


def nearest_lev(s: str, gt: list[str]) -> int:
    return min(levenshtein(s, g) for g in gt)


__all__ = ["load_gt", "score_run", "precision", "discover_runs", "frame_timing",
           "char_confusions", "nearest_lev", "wilson", "ENGINES", "CHANNELS"]
