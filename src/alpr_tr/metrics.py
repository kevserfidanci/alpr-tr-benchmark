"""Evaluation metrics. Ground truth is used only here, never in the pipeline."""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def substitutions(ref: str, hyp: str) -> list[tuple[str, str]]:
    """Character substitutions (ref_char, hyp_char) on an optimal Levenshtein alignment.
    Insertions and deletions are not returned."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    out, i, j = [], n, m
    while i > 0 and j > 0:
        if d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict:
    """Exact (binomial) two-sided McNemar test on paired binary outcomes."""
    assert len(a) == len(b)
    b01 = sum(1 for x, y in zip(a, b) if x and not y)   # a correct, b wrong
    b10 = sum(1 for x, y in zip(a, b) if y and not x)   # b correct, a wrong
    n = b01 + b10
    if n == 0:
        p = 1.0
    else:
        k = min(b01, b10)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        p = min(1.0, 2 * tail)
    return {"a_only": b01, "b_only": b10, "discordant": n, "p_value": p}


def vote(candidates: Iterable[str]) -> str | None:
    """Majority vote; ties go to the candidate that reached the top count first
    (i.e. the earliest of the tied strings in reading order)."""
    cands = [c for c in candidates if c]
    if not cands:
        return None
    counts = Counter(cands)
    top = max(counts.values())
    for c in cands:
        if counts[c] == top:
            return c
    return None


def convergence_index(candidates: Sequence[str]) -> int | None:
    """Smallest k (1-based) such that the vote over the first j readings equals the final
    vote for every j >= k."""
    cands = [c for c in candidates if c]
    if not cands:
        return None
    final = vote(cands)
    k = len(cands)
    for j in range(len(cands), 0, -1):
        if vote(cands[:j]) == final:
            k = j
        else:
            break
    return k
