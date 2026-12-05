"""Parse the integer answer from a final reply (D-22).

Only two places in a reply are ever read:
  1. The rest of the line after the LAST "Final answer" marker. Markdown is stripped first, so bold/heading variants
     ("**Final answer:** 5", "Final Answer: **5**", "### Final answer") and "The final answer is 5" all match. If that
     line holds nothing, the next non-empty line is used ("Final answer:\\n**5**"). The first number there is the answer.
  2. Otherwise the reply's last non-empty line, if every number on it has the same value
     ("There are three boats in the image." -> 3). Number words are therefore only ever read on the final line.
Number tokens are stand-alone integers (never digits glued to letters such as "15ml", never decimals) and English
number words zero..thirty. Class names that contain digits are removed before parsing, so a class name never
supplies the count.
A bound or a range at the answer ("at least 10", "over 10", "10+", "3-4", "3 to 4", "between 3 and 5", "two or three")
is not a count: no answer, method "bound_or_range". An approximate point estimate ("about 10") is kept as 10.

Returns (value, method), method in {final_line, last_line, bound_or_range, none}.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

_UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
         "seventeen eighteen nineteen".split()
NUMBER_WORDS: dict[str, int] = {w: i for i, w in enumerate(_UNITS)}
NUMBER_WORDS["twenty"] = 20
NUMBER_WORDS["thirty"] = 30
for _i, _u in enumerate(_UNITS[1:10], start=1):
    NUMBER_WORDS[f"twenty-{_u}"] = 20 + _i

_WORD_ALT = "|".join(
    [r"twenty[\s-]+(?:" + "|".join(_UNITS[1:10]) + ")"]
    + sorted((w for w in NUMBER_WORDS if "-" not in w), key=len, reverse=True)
)
# digits: not glued to letters/digits/decimal marks on either side ("15ml", "2.5", "1,000", "x5" are not counts)
_DIGITS = r"(?<![\w.,])\d+(?!\w|[.,]\d)"
_TOKEN = re.compile(rf"(?P<d>{_DIGITS})|(?<![\w-])(?P<w>{_WORD_ALT})(?![\w-])", re.I)
_FINAL = re.compile(r"final[\s_]*answer\b\s*(?:is\b)?\s*[:=\-–—]?", re.I)
_BOUND_BEFORE = re.compile(
    r"(?:at\s+least|at\s+most|more\s+than|less\s+than|fewer\s+than|greater\s+than|no\s+more\s+than|no\s+fewer\s+than|"
    r"no\s+less\s+than|upwards\s+of|in\s+excess\s+of|up\s+to|over|under|above|below|between)\s*[:~]?\s*$", re.I)
_BOUND_AFTER = re.compile(
    rf"^\s*(?:\+|plus\b|or\s+more\b|or\s+fewer\b|or\s+less\b|and\s+up\b|and\s+above\b|"
    rf"(?:-|–|—|to|or)\s*(?:{_DIGITS}|(?:{_WORD_ALT})\b))", re.I)  # "3 and 5" alone is not a range
_NO_ONE = re.compile(r"\bno\s+$", re.I)


def _strip_markdown(text: str) -> str:
    text = re.sub(r"[*`]+", "", text)
    text = re.sub(r"__+", "", text)
    return re.sub(r"(?m)^[ \t]*#+[ \t]*", "", text)


def _remove_class_names(text: str, class_names: Iterable[str]) -> str:
    """Blank out class names that contain a digit ("15ml cap", "50ml tubes"), longest first."""
    for name in sorted({n for n in class_names if n and re.search(r"\d", n)}, key=len, reverse=True):
        pat = r"\s+".join(re.escape(p) for p in name.split()) + r"(?:e?s)?(?!\w)"
        text = re.sub(pat, " ", text, flags=re.I)
    return text


def _tokens(seg: str) -> list[tuple[int, int, int]]:
    """(value, start, end) for every number token in seg."""
    out = []
    for m in _TOKEN.finditer(seg):
        if m.group("d") is not None:
            out.append((int(m.group("d")), m.start(), m.end()))
            continue
        word = re.sub(r"[\s-]+", "-", m.group("w").lower())
        if word == "one" and _NO_ONE.search(seg[:m.start()]):
            continue  # "no one" is not the number 1
        out.append((NUMBER_WORDS[word], m.start(), m.end()))
    return out


def _hedged(seg: str, start: int, end: int) -> bool:
    return bool(_BOUND_BEFORE.search(seg[:start]) or _BOUND_AFTER.match(seg[end:]))


def _final_segment(text: str) -> Optional[str]:
    hits = list(_FINAL.finditer(text))
    if not hits:
        return None
    rest = text[hits[-1].end():]
    line, _, after = rest.partition("\n")
    if re.sub(r"[\s:.\-=]+", "", line):
        return line
    for nxt in after.split("\n"):
        if nxt.strip():
            return nxt
    return ""


def parse_answer(text: Optional[str], class_names: Iterable[str] = ()) -> tuple[Optional[int], str]:
    if not text or not text.strip():
        return None, "none"
    clean = _remove_class_names(_strip_markdown(text), class_names)

    seg = _final_segment(clean)
    if seg:
        toks = _tokens(seg)
        if toks:
            v, s, e = toks[0]
            return (None, "bound_or_range") if _hedged(seg, s, e) else (v, "final_line")

    lines = [ln for ln in clean.split("\n") if ln.strip()]
    if not lines:
        return None, "none"
    last = lines[-1]
    toks = _tokens(last)
    if not toks:
        return None, "none"
    if any(_hedged(last, s, e) for _, s, e in toks):
        return None, "bound_or_range"
    values = {v for v, _, _ in toks}
    return (values.pop(), "last_line") if len(values) == 1 else (None, "none")
