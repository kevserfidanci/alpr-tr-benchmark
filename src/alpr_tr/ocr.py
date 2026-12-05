"""OCR engine wrappers (EasyOCR and PaddleOCR 2.x). Behaviour as in v5.1:

EasyOCR   readtext(detail=0, allowlist A-Z 0-9 space); fragments joined.
PaddleOCR ocr(img, cls=True); fragments with confidence >= 0.60 joined; if none passes,
          the single most confident fragment is used.

Both return the raw joined text; plate extraction / correction happens in analysis.

PaddlePaddle 2.x (CUDA 11.8) and PyTorch (CUDA 12.x) need different CUDA/cuDNN DLLs that
clash when both are visible to one process on Windows. PaddleOCR therefore runs in its own
worker process (``isolated=True``), optionally with the Python interpreter of a separate
environment (``python=``) that holds PaddlePaddle and its CUDA libraries. Crops are sent
through a pipe; the measured PaddleOCR time includes this transfer (about a millisecond
for a plate crop).
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys

ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "


class EasyEngine:
    def __init__(self, gpu: bool = True):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(self, img) -> str:
        res = self.reader.readtext(img, detail=0, paragraph=False, allowlist=ALLOWLIST)
        return "".join(res).strip() if res else ""


def parse_paddle(res, th: float) -> str:
    """Join PaddleOCR 2.x fragments: confidence >= th, else the most confident one."""
    if not res or not res[0]:
        return ""
    items = [s for s in res[0] if len(s) > 1 and len(s[1]) > 1]
    if not items:
        return ""
    keep = [s[1][0] for s in items if s[1][1] >= th]
    if not keep:
        keep = [max(items, key=lambda s: s[1][1])[1][0]]
    return "".join(keep)


def _versions() -> dict:
    from importlib import metadata
    info = {"python": sys.version.split()[0], "executable": sys.executable}
    for m in ("paddleocr", "paddlepaddle-gpu", "paddlepaddle", "numpy", "opencv-python"):
        try:
            info[m] = metadata.version(m)
        except Exception:  # noqa: BLE001
            pass
    return info


def _build(kind: str, gpu: bool, ocr_version: str | None = None):
    if kind == "echo":                     # used by the unit tests only
        return lambda img: [[[None, (f"{img.shape[1]}x{img.shape[0]}", 0.99)]]]
    for name in ("ppocr", "paddle", "paddlex"):
        logging.getLogger(name).setLevel(logging.ERROR)
    import paddleocr
    if int(paddleocr.__version__.split(".")[0]) >= 3:
        raise RuntimeError("PaddleOCR 3.x changed its API; install the version pinned "
                           "in requirements.txt (2.x).")
    from paddleocr import PaddleOCR
    kw = {"ocr_version": ocr_version} if ocr_version else {}
    ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False, use_gpu=gpu, **kw)
    return lambda img: ocr.ocr(img, cls=True)


def _env_dll_dirs() -> dict:
    """Make the worker interpreter's own conda CUDA/cuDNN DLLs visible to Paddle.

    Paddle loads cudnn64_8.dll, cublas64_11.dll, ... at the first GPU call. They live in
    <env>\\Library\\bin of the PaddleOCR environment, which is not on PATH when the
    worker is started from the main environment. The folder is put first on PATH,
    registered with add_dll_directory and passed to Paddle's FLAGS_*_dir options; cuDNN
    is pre-loaded so that a missing library fails at start-up with a clear message.
    """
    base = os.path.dirname(sys.executable)
    lib = os.path.join(base, "Library", "bin")
    dirs = [d for d in (lib, os.path.join(base, "Library", "usr", "bin"),
                        os.path.join(base, "Library", "mingw-w64", "bin"),
                        os.path.join(base, "DLLs")) if os.path.isdir(d)]
    for d in reversed(dirs):
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            _DLL_HANDLES.append(os.add_dll_directory(d))
    info = {"dll_dir": lib if os.path.isdir(lib) else None}
    if os.name == "nt" and os.path.isdir(lib):
        for flag in ("cudnn", "cuda", "cublas", "cusolver", "cusparse", "curand", "cupti"):
            os.environ.setdefault(f"FLAGS_{flag}_dir", lib)
        cudnn = os.path.join(lib, "cudnn64_8.dll")
        info["cudnn64_8.dll"] = os.path.exists(cudnn)
        if os.path.exists(cudnn):
            import ctypes
            ctypes.WinDLL(cudnn)          # raises OSError naming the problem
    return info


_DLL_HANDLES: list = []


def _worker(conn, kind: str, gpu: bool, mem_limit_mb: int | None = None,
            ocr_version: str | None = None):
    # Paddle's allocator: grow on demand and stay below a hard limit so that PyTorch
    # (YOLO, EasyOCR) keeps enough VRAM; an overflow into shared system memory slows
    # every GPU call by an order of magnitude on Windows.
    os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
    if mem_limit_mb:
        os.environ["FLAGS_gpu_memory_limit_mb"] = str(int(mem_limit_mb))
    try:
        dll_info = _env_dll_dirs()
        run = _build(kind, gpu, ocr_version)
        if kind == "paddle" and gpu:
            import numpy as np
            run(np.full((48, 160, 3), 255, np.uint8))   # first GPU call: loads cuDNN now
    except Exception as e:  # noqa: BLE001
        conn.send(("err", repr(e)))
        return
    conn.send(("ok", dict(_versions(), **dll_info)))
    while True:
        img = conn.recv()
        if img is None:
            break
        try:
            conn.send(("ok", run(img)))
        except Exception as e:  # noqa: BLE001
            conn.send(("err", repr(e)))


class PaddleEngine:
    def __init__(self, gpu: bool = True, conf_threshold: float = 0.60,
                 isolated: bool = True, python: str | None = None,
                 mem_limit_mb: int | None = 2048, ocr_version: str | None = None,
                 _kind: str = "paddle"):
        self.th = conf_threshold
        self.proc = None
        self.info = None
        self._args = (gpu, isolated, python, mem_limit_mb, ocr_version, _kind)
        self.start()

    def start(self):
        gpu, isolated, python, mem_limit_mb, ocr_version, kind = self._args
        if isolated:
            ctx = mp.get_context("spawn")
            if python:
                if not os.path.exists(python):
                    raise FileNotFoundError(f"paddle_python not found: {python}")
                ctx.set_executable(python)
            self.conn, child = ctx.Pipe()
            self.proc = ctx.Process(target=_worker,
                                    args=(child, kind, gpu, mem_limit_mb, ocr_version),
                                    daemon=True)
            self.proc.start()
            status, msg = self.conn.recv()
            if status != "ok":
                raise RuntimeError(f"PaddleOCR worker failed to start: {msg}")
            self.info = dict(msg, mem_limit_mb=mem_limit_mb, ocr_version=ocr_version)
        else:
            self.run = _build(kind, gpu, ocr_version)
            self.info = dict(_versions(), ocr_version=ocr_version)

    def restart(self):
        """Fresh worker (releases all Paddle GPU memory); used before every run."""
        self.close()
        self.start()

    def _ocr(self, img):
        if self.proc is None:
            return self.run(img)
        self.conn.send(img)
        status, val = self.conn.recv()
        if status != "ok":
            raise RuntimeError(f"PaddleOCR error: {val}")
        return val

    def read(self, img) -> str:
        return parse_paddle(self._ocr(img), self.th)

    def close(self):
        if self.proc is not None and self.proc.is_alive():
            self.conn.send(None)
            self.proc.join(timeout=10)
            if self.proc.is_alive():
                self.proc.terminate()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass
