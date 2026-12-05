"""Synthetic degradations G1-G6 and resolution scenarios (Table 2).

Ported from v5.1 ``VideoPreprocessor``. The only change is that all randomness comes from
an explicit ``numpy.random.Generator`` so that every run is reproducible: the pipeline
seeds it with (seed, frame index).
"""
from __future__ import annotations

import cv2
import numpy as np

PERSPECTIVE_DEG = 30.0      # G2
FOG_BETA = 0.5              # G3 Koschmieder scattering coefficient
FOG_A = 200.0               # G3 atmospheric light
NIGHT_GAMMA = 0.35          # G4 darkening exponent 1/gamma ~= 2.86
NIGHT_SIGMA = 20.0          # G4 Gaussian noise
BLUR_L_MAX = 30             # G5/G6: L = 30 * severity

# condition name -> (function key, severity)
CONDITIONS = {
    "G1_clear": ("clear", 0.0),
    "G2_angle30": ("angle", 0.5),
    "G3_rainfog": ("rainfog", 0.5),
    "G4_night": ("night", 0.7),
    "G5_blur15": ("blur", 0.5),
    "G6_blur30": ("blur", 1.0),
    "R480p": ("res", (854, 480)),
    "R360p": ("res", (640, 360)),
}


def perspective(f: np.ndarray, deg: float = PERSPECTIVE_DEG) -> np.ndarray:
    """G2: homography of a camera rotated `deg` degrees about its vertical axis,
    re-centred so the image centre stays fixed."""
    h, w = f.shape[:2]
    a = np.deg2rad(deg)
    fx = float(w)
    K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], dtype=np.float64)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Hr = K @ R @ np.linalg.inv(K)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = cv2.perspectiveTransform(src[None], Hr)[0]
    c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), Hr)[0, 0]
    dst = (dst + (np.float32([w / 2, h / 2]) - c)).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(f, H, (w, h), borderMode=cv2.BORDER_REPLICATE)


def rain(f: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    """G3: thin rain streaks with random position, length-scaled by severity."""
    h, w = f.shape[:2]
    r = f.copy()
    n = int(300 * (0.3 + s * 0.6) * (h * w) / (1920 * 1080))
    ang = np.deg2rad(int(rng.integers(-10, 10)))
    ln = int(15 + s * 20)
    for _ in range(n):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        col = int(rng.integers(180, 220))
        thick = int(rng.integers(1, 3))
        cv2.line(r, (x, y), (int(x + ln * np.sin(ang)), int(y + ln * np.cos(ang))),
                 (col, col, col), thick)
    return r


def fog(f: np.ndarray, beta: float = FOG_BETA, A: float = FOG_A) -> np.ndarray:
    """G3: Koschmieder model I' = I t + A (1 - t), t = exp(-beta d), with depth d
    approximated by the vertical coordinate (top = far, d = 1; bottom = near, d = 0)."""
    h = f.shape[0]
    d = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None, None]
    t = np.exp(-beta * d)
    return np.clip(f.astype(np.float32) * t + A * (1.0 - t), 0, 255).astype(np.uint8)


def night(f: np.ndarray, rng: np.random.Generator, gamma: float = NIGHT_GAMMA,
          sigma: float = NIGHT_SIGMA) -> np.ndarray:
    """G4: I' = 255 (I/255)^(1/gamma) followed by zero-mean Gaussian noise."""
    lut = np.array([np.clip(((i / 255.0) ** (1.0 / gamma)) * 255.0, 0, 255)
                    for i in range(256)], dtype=np.uint8)
    r = cv2.LUT(f, lut)
    noise = rng.normal(0, sigma, r.shape)
    return np.clip(r.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def motion_blur(f: np.ndarray, s: float) -> np.ndarray:
    """G5/G6: horizontal linear PSF of length L = 30 s (15 px or 30 px)."""
    L = max(1, int(round(BLUR_L_MAX * s)))
    k = np.ones((1, L), dtype=np.float32) / L
    return cv2.filter2D(f, -1, k)


def downscale(f: np.ndarray, target: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Resolution scenario: shrink (never enlarge) to fit target (w, h), INTER_AREA.
    Returns the small frame and the scale factor small/original."""
    h, w = f.shape[:2]
    tw, th = target
    if w <= tw and h <= th:
        return f, 1.0
    r = min(tw / w, th / h)
    return cv2.resize(f, (max(1, round(w * r)), max(1, round(h * r))),
                      interpolation=cv2.INTER_AREA), r


def apply(frame: np.ndarray, condition: str, rng: np.random.Generator) -> np.ndarray:
    """Apply a G1-G6 condition. Resolution scenarios are handled by the pipeline."""
    kind, sev = CONDITIONS[condition]
    if kind == "clear" or kind == "res":
        return frame
    if kind == "angle":
        return perspective(frame)
    if kind == "rainfog":
        return fog(rain(frame, sev, rng))
    if kind == "night":
        return night(frame, rng)
    if kind == "blur":
        return motion_blur(frame, sev)
    raise ValueError(condition)
