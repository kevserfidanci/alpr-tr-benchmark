# All plate strings in this file are synthetic: they reproduce the formats and the OCR
# confusions studied in the paper and do not refer to any vehicle. The ground-truth
# lists are not public (KVKK); tests that need them are skipped without them.
import csv
import glob
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from alpr_tr import degrade, enhance  # noqa: E402
from alpr_tr.analysis import load_gt, score_run  # noqa: E402
from alpr_tr.metrics import (convergence_index, levenshtein, mcnemar_exact,  # noqa: E402
                             substitutions, vote, wilson)
from alpr_tr.plate import (extract_plate_text, is_valid, legalize, legalize_v51,  # noqa
                           normalize)

GT = {os.path.basename(p)[:-4]: load_gt(p)
      for p in sorted(glob.glob(os.path.join(ROOT, "data", "ground_truth", "*.txt")))}
ALL_TR = [g for v in GT.values() for g in v if is_valid(g)]


# ---------------- TR Legalization ---------------------------------------------------------
def _random_plates(n=20000, seed=0):
    from alpr_tr.plate import PLATE_LETTERS, TEMPLATES
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        nl, nd = TEMPLATES[rng.integers(len(TEMPLATES))]
        prov = f"{rng.integers(1, 82):02d}"
        letters = "".join(rng.choice(list(PLATE_LETTERS), nl))
        digits = "".join(rng.choice(list("0123456789"), nd))
        out.append(prov + letters + digits)
    return out


def test_valid_plates_are_fixed_points():
    """A correct reading must never be changed by the correction layer
    (20,000 random synthetic plates covering all six formats, plus the GT if present)."""
    for g in _random_plates() + ALL_TR:
        assert is_valid(g), g
        assert normalize(legalize(g)) == g, g


@pytest.mark.skipif(not ALL_TR, reason="ground-truth lists are not public (KVKK)")
def test_v51_rewrote_correct_readings():
    changed = [g for g in ALL_TR if normalize(legalize_v51(g)) != g]
    assert len(changed) == 40          # documented in AUDIT.md


def test_v51_rewrites_synthetic_examples():
    """The two failure modes of v5.1 on synthetic plates; the new layer keeps them."""
    assert legalize_v51("06KTS481") == "06 KT 5481"     # S read as 5: 99 XXX 999 -> 99 XX 9999
    assert legalize_v51("45K0718") == "45 KO 718"       # 0 read as O: 99 X 9999 -> 99 XX 999
    assert legalize("06KTS481") == "06 KTS 481" and legalize("45K0718") == "45 K 0718"


@pytest.mark.parametrize("ocr,expected", [
    ("06KTS48I", "06 KTS 481"),     # I -> 1 in digit group
    ("3AMSH264", "34 MSH 264"),     # A -> 4 in province
    ("84PRT519", "34 PRT 519"),     # province repair 84 -> 34
    ("34ZC41I6", "34 ZC 4116"),     # I -> 1, 2-letter template preferred
    ("34Z0C123", None),             # ambiguous: 34 ZOC 123 vs 34 Z 06123
    ("34ZOC1Z3", "34 ZOC 123"),     # Z -> 2 in digit group
    ("34MSH264TR", "34 MSH 264"),   # trailing TR dropped
    ("45K0718", "45 K 0718"),       # 1-letter plate kept
    ("34ABC1234", None),            # 3 letters + 4 digits is not admissible
    ("99ABC123", "09 ABC 123"),     # 9x -> 0x
    ("WX4521LM", None),             # foreign-format string
    ("", None),
])
def test_legalize_cases(ocr, expected):
    assert legalize(ocr) == expected


def test_is_valid():
    assert is_valid("34 MSH 264") and is_valid("45K0718") and is_valid("34RTK52")
    assert not is_valid("00ABC123") and not is_valid("82ABC123") and not is_valid("34QAB123")


def test_extract():
    assert extract_plate_text("TR 34 MSH 264") == "34 MSH 264"
    assert extract_plate_text("TR34MSH264") == "34 MSH 264"
    assert extract_plate_text("06 KTS 48I") == "06 KTS 48I"


# ---------------- metrics -----------------------------------------------------------------
def test_wilson_matches_paper_values():
    lo, hi = wilson(28, 28)
    assert round(100 * lo, 1) == 87.9 and hi == pytest.approx(1.0)
    lo, hi = wilson(89, 108)
    assert (round(100 * lo, 1), round(100 * hi, 1)) == (74.2, 88.4)


def test_mcnemar():
    a = [True] * 10 + [False] * 5
    b = [True] * 5 + [False] * 10
    r = mcnemar_exact(a, b)
    assert r["a_only"] == 5 and r["b_only"] == 0
    assert abs(r["p_value"] - 0.0625) < 1e-12
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_vote_and_convergence():
    assert vote(["A", "B", "B", "A"]) == "A"          # tie -> earliest
    assert vote(["", "B", "C", "B"]) == "B"
    assert vote(["", ""]) is None
    assert convergence_index(["X", "Y", "Y", "Y"]) == 3
    assert convergence_index(["Y", "Y", "Y"]) == 1


def test_levenshtein_and_substitutions():
    assert levenshtein("34MSH264", "34M5H264") == 1
    assert substitutions("34MSH264", "34M5H264") == [("S", "5")]
    assert substitutions("06KTS481", "06KTS4811") == []


# ---------------- degradations / enhancement --------------------------------------------
def test_degradations_are_deterministic():
    img = (np.random.default_rng(1).random((120, 200, 3)) * 255).astype(np.uint8)
    for c in degrade.CONDITIONS:
        a = degrade.apply(img, c, np.random.default_rng([0, 7]))
        b = degrade.apply(img, c, np.random.default_rng([0, 7]))
        assert a.shape == img.shape and np.array_equal(a, b), c
    assert degrade.downscale(np.zeros((1080, 1920, 3), np.uint8), (854, 480))[0].shape == (480, 853, 3)


def test_enhance_shapes():
    crop = (np.random.default_rng(2).random((30, 90, 3)) * 255).astype(np.uint8)
    for c in degrade.CONDITIONS:
        for f in ("off", "on"):
            out = enhance.enhance(crop, c, f)
            assert out.shape == (90, 270)
    big = (np.random.default_rng(3).random((580, 700, 3)) * 255).astype(np.uint8)
    assert max(enhance.enhance(big, "G1_clear", "off").shape) == 960


# ---------------- analysis on a synthetic log ----------------------------------------------
def test_score_run(tmp_path):
    p = tmp_path / "reads.csv"
    rows = [  # track 1: correct after correction, track 2: wrong, track 3: correct raw
        (1, 1, "06 KTS 48I", "x"), (1, 2, "06KTS481", "x"), (1, 3, "06KTS48I", ""),
        (2, 1, "12345", ""),
        (3, 1, "TR 34 MSH 264", "34MSH264"),
    ]
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "read_no", "x1", "y1", "x2", "y2", "area",
                    "det_conf", "easy_text", "paddle_text", "t_filter", "t_easy", "t_paddle"])
        for tid, k, ptxt, etxt in rows:
            w.writerow([k, tid, k, 0, 0, 1, 1, 1, 0.9, etxt, ptxt, 0, 0, 0])
    s = score_run(str(p), ["06KTS481", "34MSH264", "06ABC123"])
    assert s.hits_any[("paddle", "raw")] == {"06KTS481", "34MSH264"}
    assert s.hits_voted[("paddle", "raw")] == {"34MSH264"}          # raw vote: 06KTS48I
    assert s.hits_voted[("paddle", "tr")] == {"06KTS481", "34MSH264"}
    assert s.hits_any[("easy", "raw")] == {"34MSH264"}


# ---------------- isolated OCR worker -------------------------------------------------------
def test_paddle_worker_process():
    from alpr_tr.ocr import PaddleEngine, parse_paddle
    eng = PaddleEngine(_kind="echo", python=sys.executable)   # spawned process
    img = np.zeros((30, 90, 3), np.uint8)
    assert eng.read(img) == "90x30"
    assert eng.info["executable"] == sys.executable
    eng.close()
    res = [[[None, ("34", 0.9)], [None, ("MSH264", 0.95)], [None, ("TR", 0.3)]]]
    assert parse_paddle(res, 0.6) == "34MSH264"
    assert parse_paddle([[[None, ("X", 0.2)], [None, ("Y", 0.4)]]], 0.6) == "Y"
