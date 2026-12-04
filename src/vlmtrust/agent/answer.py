"""Parse the integer answer from a final reply (D-22)."""
from __future__ import annotations

import re
from typing import Optional

NUMBER_WORDS = {
    w: i for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four twenty-five "
        "twenty-six twenty-seven twenty-eight twenty-nine thirty".split()
    )
}
_TOKEN = re.compile(r"(?<![\w.])(\d+)(?![\d.]*\d)|\b(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b", re.I)
_FINAL = re.compile(r"final\s*answer", re.I)


def _first_number(s: str) -> Optional[int]:
    m = _TOKEN.search(s)
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else NUMBER_WORDS[m.group(2).lower()]


def parse_answer(text: Optional[str]) -> tuple[Optional[int], str]:
    """Returns (value, method). method in {final_line, bare, none}.

    1. Last "Final answer" occurrence: first integer or number word on the rest of that line.
    2. Else, if the whole reply is a single integer / number word (punctuation/markdown stripped).
    3. Else None (counted as a parse failure, reported).
    """
    if not text:
        return None, "none"
    hits = list(_FINAL.finditer(text))
    if hits:
        rest = text[hits[-1].end():].split("\n", 1)[0]
        v = _first_number(rest)
        if v is not None:
            return v, "final_line"
    bare = re.sub(r"[*_`.\s:]+", " ", text).strip().lower()
    if re.fullmatch(r"\d+", bare):
        return int(bare), "bare"
    if bare in NUMBER_WORDS:
        return NUMBER_WORDS[bare], "bare"
    return None, "none"
