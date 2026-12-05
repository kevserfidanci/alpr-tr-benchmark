"""GPU state logging via nvidia-smi (temperature, clocks, memory, power).

Used to document that throughput was measured under comparable thermal/memory
conditions, and to wait for the GPU to cool down between runs.
"""
from __future__ import annotations

import shutil
import subprocess
import time

FIELDS = ["temperature.gpu", "clocks.sm", "clocks.max.sm", "memory.used", "memory.total",
          "utilization.gpu", "power.draw", "pstate"]


def query() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, f"--query-gpu={','.join(FIELDS)}",
                              "--format=csv,noheader,nounits", "-i", "0"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return None
    vals = [v.strip() for v in out.split(",")]
    if len(vals) != len(FIELDS):
        return None
    d = {}
    for k, v in zip(FIELDS, vals):
        try:
            d[k] = float(v)
        except ValueError:
            d[k] = v
    return d


def wait_cool(max_temp: float, timeout_s: float = 900, poll_s: float = 10, log=print) -> dict | None:
    """Block until the GPU temperature is <= max_temp (or timeout). Returns last reading."""
    t0 = time.time()
    q = query()
    while q and isinstance(q.get("temperature.gpu"), float) and q["temperature.gpu"] > max_temp:
        if time.time() - t0 > timeout_s:
            log(f"  GPU still {q['temperature.gpu']:.0f} C after {timeout_s:.0f} s, continuing")
            break
        log(f"  cooling: GPU {q['temperature.gpu']:.0f} C > {max_temp:.0f} C, waiting…")
        time.sleep(poll_s)
        q = query()
    return q
