"""Plate-crop pre-processing (Section 3.1, Table 2). Ported unchanged from v5.1.

F-off : adaptive gamma + Lanczos x3 + unsharp masking
F-on  : scenario-specific counter-filter, then the same F-off chain
"""
from __future__ import annotations

import cv2
import numpy as np

UNSHARP_K = 1.0
UPSCALE = 3.0
MAX_SIDE = 960   # cap of the upscaled crop (px); only very large boxes are affected
NIGHT_LIFT_GAMMA = 0.35
_SHARPEN_3x3 = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
_UNSHARP_3x3 = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32)


def adaptive_gamma(gray: np.ndarray) -> np.ndarray:
    """Eq. 1: mean < 60 -> gamma 0.4 (brighten); mean > 180 -> gamma 3.0; else unchanged."""
    m = float(np.mean(gray))
    if m > 180:
        g = 3.0
    elif m < 60:
        g = 0.4
    else:
        return gray
    lut = np.array([np.clip((i / 255.0) ** g * 255.0, 0, 255) for i in range(256)],
                   dtype=np.uint8)
    return cv2.LUT(gray, lut)


def clahe_lab(bgr: np.ndarray, clip: float, tiles=(8, 8)) -> np.ndarray:
    l, a, b = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def upscale_sharpen(gray: np.ndarray) -> np.ndarray:
    """Lanczos x3 (capped so that the longer side is at most MAX_SIDE), then Eq. 3 unsharp
    masking g = f + k (f - Gauss5x5,s=1.5(f)).

    The cap only affects boxes wider/taller than 320 px (plate crops are typically
    80-130 px wide). Without it a single large (usually false-positive) box is enlarged to
    ~2000 px, EasyOCR then reserves several GB of GPU memory and, on an 8 GB laptop GPU,
    every later GPU call spills into shared system memory."""
    h, w = gray.shape
    s = min(UPSCALE, MAX_SIDE / max(h, w))
    s = max(s, 1.0)
    big = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))),
                     interpolation=cv2.INTER_LANCZOS4)
    bl = cv2.GaussianBlur(big, (5, 5), 1.5)
    return cv2.addWeighted(big, 1.0 + UNSHARP_K, bl, -UNSHARP_K, 0).clip(0, 255).astype(np.uint8)


def filter_off(bgr: np.ndarray):
    if bgr is None or bgr.size == 0:
        return None
    return upscale_sharpen(adaptive_gamma(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))


def filter_on(bgr: np.ndarray, condition: str):
    if bgr is None or bgr.size == 0:
        return None
    x = bgr.copy()
    if condition == "G2_angle30":
        x = clahe_lab(x, 2.5)
        x = cv2.bilateralFilter(x, d=9, sigmaColor=75, sigmaSpace=75)
        x = cv2.filter2D(x, -1, _SHARPEN_3x3)
    elif condition == "G3_rainfog":
        x = clahe_lab(x, 3.5)
        x = cv2.bilateralFilter(x, d=9, sigmaColor=75, sigmaSpace=75)
    elif condition == "G4_night":
        lut = np.array([np.clip((i / 255.0) ** NIGHT_LIFT_GAMMA * 255, 0, 255)
                        for i in range(256)], dtype=np.uint8)
        x = cv2.convertScaleAbs(cv2.LUT(x, lut), alpha=1.3, beta=8)
        x = clahe_lab(x, 3.0)
    elif condition in ("G5_blur15", "G6_blur30"):
        x = cv2.medianBlur(x, 3)
        x = cv2.filter2D(x, -1, _UNSHARP_3x3)
    elif condition in ("R480p", "R360p"):
        x = clahe_lab(x, 3.0)
        x = cv2.bilateralFilter(x, d=5, sigmaColor=35, sigmaSpace=35)
    else:  # G1
        x = clahe_lab(x, 2.0)
    return upscale_sharpen(adaptive_gamma(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)))


def enhance(bgr: np.ndarray, condition: str, filter_mode: str):
    return filter_on(bgr, condition) if filter_mode == "on" else filter_off(bgr)
