"""Turkish licence-plate string handling: OCR text extraction, syntax validation and
the TR Legalization correction layer.

Nothing in this module looks at ground truth. The correction layer is an open-set,
rule-based mapping from an OCR string to the closest syntactically valid Turkish
civilian plate (or ``None``).

Turkish civilian plate syntax (Highway Traffic Regulation): a two-digit province code
01-81, followed by one of six letter/digit groups

    1 letter  + 4 or 5 digits
    2 letters + 3 or 4 digits
    3 letters + 2 or 3 digits

Letters exclude Q, W, X and the Turkish-specific characters (Ç, Ğ, İ, Ö, Ş, Ü).
"""
from __future__ import annotations

import re
from typing import Optional

# Letters allowed on Turkish civilian plates (A-Z without Q, W, X).
PLATE_LETTERS = "ABCDEFGHIJKLMNOPRSTUVYZ"

# (letters, digits) templates of Table 4.
TEMPLATES = [(1, 4), (1, 5), (2, 3), (2, 4), (3, 2), (3, 3)]

PLATE_REGEX = re.compile(
    r"^(0[1-9]|[1-7][0-9]|8[01])"
    r"([A-PR-VYZ]\d{4,5}|[A-PR-VYZ]{2}\d{3,4}|[A-PR-VYZ]{3}\d{2,3})$"
)

# Directed confusion tables (Steps 2 and 3 of the layer).
LETTER_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "T": "1",
                   "J": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "C": "6", "B": "8",
                   "P": "9"}
DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B",
                   "9": "P"}

# Province-code repairs for codes outside 01-81 (Step 1).
PROVINCE_FIX = {"84": "34", "85": "35", "90": "10"}

# v5.1 used (\d{2,5})[A-Z]{0,3} for the last group, which silently dropped a final digit
# misread as a letter ("06KTS48I" -> "06 KTS 48"; synthetic example). The last group now keeps up to five
# alphanumerics so that the correction layer can repair them.
_EXTRACT_RE = re.compile(r"(?<![A-Z0-9])(\d{2})\s*([A-Z]{1,3})\s*([0-9A-Z]{2,5})")


def normalize(s: Optional[str]) -> str:
    """Upper-case and keep only A-Z and 0-9."""
    return re.sub(r"[^A-Z0-9]", "", s.upper()) if s else ""


def is_valid(s: Optional[str]) -> bool:
    """True if the (normalised) string is a syntactically valid Turkish civilian plate."""
    return bool(PLATE_REGEX.match(normalize(s)))


def extract_plate_text(text: Optional[str]) -> str:
    """Pull a plate-like substring out of raw OCR text (v5.1 ``ocr_metninden_plaka_cikart``
    with a wider last group): first a ``NN L{1,3} X{2,5}`` pattern, then the same after
    removing a leading ``TR`` country code, otherwise the text itself (truncated to 9
    characters if longer than 10)."""
    if not text:
        return ""
    t = text.strip().upper()
    m = _EXTRACT_RE.search(t)
    if m:
        return f"{m.group(1)} {m.group(2)} {m.group(3)}"
    t2 = re.sub(r"^T\s*R\s*", "", t).strip()
    if t2 != t:
        m2 = _EXTRACT_RE.search(t2)
        if m2:
            return f"{m2.group(1)} {m2.group(2)} {m2.group(3)}"
        return t2
    n = re.sub(r"[^A-Z0-9]", "", t)
    return n[:9] if len(n) > 10 else text


def _province(code: str) -> Optional[str]:
    """Step 1: repair the two-character province code; None if it cannot be repaired."""
    c = "".join(LETTER_TO_DIGIT.get(ch, ch) if not ch.isdigit() else ch for ch in code)
    if not c.isdigit():
        return None
    if 1 <= int(c) <= 81:
        return c
    if c in PROVINCE_FIX:
        c = PROVINCE_FIX[c]
    elif c[0] == "8":
        c = "3" + c[1]
    elif c[0] == "9":
        c = "0" + c[1]
    else:
        return None
    return c if 1 <= int(c) <= 81 else None


def _map_group(chars: str, want_letters: bool) -> Optional[tuple[str, int]]:
    """Map a group to letters (or digits) with the directed tables.
    Returns (mapped string, number of substitutions) or None if impossible."""
    out, subs = [], 0
    for ch in chars:
        if want_letters:
            if ch.isalpha():
                if ch not in PLATE_LETTERS:
                    return None
                out.append(ch)
            elif ch in DIGIT_TO_LETTER:
                out.append(DIGIT_TO_LETTER[ch]); subs += 1
            else:
                return None
        else:
            if ch.isdigit():
                out.append(ch)
            elif ch in LETTER_TO_DIGIT:
                out.append(LETTER_TO_DIGIT[ch]); subs += 1
            else:
                return None
    return "".join(out), subs


def legalize(text: Optional[str]) -> Optional[str]:
    """TR Legalization layer (Steps 1-4). Returns a valid plate as ``"NN L DDDD"`` or None.

    Step 1  province code: letters mapped to digits; codes outside 01-81 repaired
            (84->34, 85->35, 90->10, 8x->3x, 9x->0x) or rejected.
    Step 2  remove Q/W/X; optionally drop up to three trailing letters after the digit
            group (e.g. a ``TR`` band read at the end), each dropped letter costing one.
    Step 3  for every admissible (letters, digits) template whose length matches,
            map digits->letters in the letter group and letters->digits in the digit
            group with the directed confusion tables.
    Step 4  among all candidates that yield a valid plate, keep those with the fewest
            edits (substitutions + dropped letters; ties: fewer dropped letters). If
            exactly one plate remains it is returned; if two different plates are equally
            close the reading is ambiguous and no correction is made (None).

    Step 4 is the correction relative to v5.1, which returned the *first* template that
    produced a valid string and therefore rewrote many correct readings
    (e.g. the synthetic ``06KTS481`` -> ``06 KT 5481``); see ``legalize_v51``.
    """
    s = normalize(text)
    if not 5 <= len(s) <= 10:
        return None
    prov = _province(s[:2])
    if prov is None:
        return None
    rest = re.sub(r"[QWX]", "", s[2:])
    variants = [(rest, 0)]
    stripped = re.sub(r"([A-Z]{1,3}\d{2,5})[A-Z]{1,3}$", r"\1", rest)
    if stripped != rest:
        variants.append((stripped, len(rest) - len(stripped)))
    cands = []
    for body, dels in variants:
        for nl, nd in TEMPLATES:
            if len(body) != nl + nd:
                continue
            a = _map_group(body[:nl], True)
            b = _map_group(body[nl:], False)
            if a is None or b is None:
                continue
            cand = f"{prov} {a[0]} {b[0]}"
            if not is_valid(cand):
                continue
            cands.append(((a[1] + b[1] + dels, dels), cand))
    if not cands:
        return None
    top = min(k for k, _ in cands)
    winners = {c for k, c in cands if k == top}
    # Ambiguous: two different plates equally close to the reading -> no correction.
    return winners.pop() if len(winners) == 1 else None


# --------------------------------------------------------------------------------------
# Original v5.1 implementation, kept only to document the difference (not used).
# --------------------------------------------------------------------------------------
_V51_D_RAK = {'O': '0', 'Q': '0', 'D': '0', 'U': '0', 'I': '1', 'L': '1', 'T': '1', 'J': '1',
              'Z': '2', 'A': '4', 'S': '5', 'G': '6', 'C': '6', 'B': '8', 'P': '9'}
_V51_D_HAR = {'0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '8': 'B', '9': 'P'}


def legalize_v51(ham: Optional[str]) -> Optional[str]:
    """Verbatim port of v5.1 ``plakayi_duzelt`` (first-match template order)."""
    if not ham:
        return None
    temiz = re.sub(r'[^A-Z0-9]', '', ham.upper())
    if not (5 <= len(temiz) <= 10):
        return None
    il = list(temiz[:2])
    for k in range(2):
        if not il[k].isdigit() and il[k] in _V51_D_RAK:
            il[k] = _V51_D_RAK[il[k]]
    il_str = ''.join(il)
    if not il_str.isdigit():
        return None
    if not (1 <= int(il_str) <= 81):
        if il_str == '84': il_str = '34'
        elif il_str == '85': il_str = '35'
        elif il_str == '90': il_str = '10'
        elif il_str[0] == '8': il_str = '3' + il_str[1]
        elif il_str[0] == '9': il_str = '0' + il_str[1]
        else: return None
        if not (1 <= int(il_str) <= 81): return None
    kalan = re.sub(r'[QWX]', '', temiz[2:])
    kalan = re.sub(r'([A-Z]{1,3}\d{2,5})[A-Z]{1,3}$', r'\1', kalan)
    for h_len, r_len in [(2, 4), (2, 3), (1, 5), (1, 4), (3, 2), (3, 3)]:
        if len(kalan) != h_len + r_len: continue
        dh = ''.join(_V51_D_HAR.get(h, h) if h.isdigit() else h for h in kalan[:h_len])
        dr = ''.join(_V51_D_RAK.get(r, r) if r.isalpha() else r for r in kalan[h_len:])
        if dh.isalpha() and dr.isdigit(): return f"{il_str} {dh} {dr}"
    return None
