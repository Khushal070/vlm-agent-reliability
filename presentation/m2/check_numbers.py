"""Check that every number on the poster, the slides and in the video script comes from results/.

Every number written as digits (or as a number word in the script) must match one of:
  1. a value in m2_numbers.load() (each with its results/ source, listed in out/numbers_used.md),
  2. the logged trace episodes shown on the poster and slide 2 (results/m2/grid/episodes_*.jsonl),
  3. a design constant from the proposal, config or DECISIONS.md, listed in DESIGN below with its source.
Numbers inside names (Qwen2.5-VL-7B, OWLv2, CS6180, M2, H1) are not data and are skipped. Figures are images rendered
straight from the results/ CSVs by figures_m2.py, so their tick labels are not checked here.

Writes out/number_check.md (every occurrence, its context and what it matched). Exit code 1 if anything is unmatched.
Run from the repo root: python presentation/m2/check_numbers.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from pptx import Presentation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m2_numbers  # noqa: E402
from build_poster import trace_quotes  # noqa: E402
from build_slides import script_sections  # noqa: E402

OUT = HERE / "out"

# number -> where it comes from (design constants, not results)
DESIGN = {
    0: "error rate 0% (proposal: 0/10/30/50); temperature 0 (proposal)",
    1: "pipeline step number; 'one' in plain speech",
    2: "pipeline step number",
    3: "3 domains (proposal); M2 grid uses 3 error rates 0/30/50 (D-31); pipeline step / section number",
    4: "4 strategies A-D and 4 error rates (proposal); 4-bit AWQ weights (D-20); step number",
    5: "pipeline step number; max 5 tool calls (proposal, D-12)",
    6: "slide number",
    7: "Dec 7, start of the final 8 days (CLAUDE.md deadlines)",
    8: "final 8 days, Dec 7-14 (CLAUDE.md deadlines)",
    9: "Dec 9 in the plan (CLAUDE.md deadlines, Phase 4)",
    10: "Dec 10 in the plan; error rate 10% (proposal)",
    11: "Dec 11 in the plan",
    12: "Dec 12 in the plan",
    14: "Dec 14, M3 deadline (CLAUDE.md deadlines)",
    41: "Team #41 (task_m2_poster.md)",
    50: "error rate 50% (proposal)",
    60: "60 images per domain in the final grid (proposal)",
    95: "95% cluster-bootstrap confidence interval (D-17)",
    100: "100% (axis end in text)",
}
WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "half": None}
NUM = re.compile(r"(?<![A-Za-z\d.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z\d])")
WORD = re.compile(r"\b(" + "|".join(k for k, v in WORDS.items() if v is not None) + r")\b", re.I)


def as_num(tok: str) -> float:
    return float(tok.replace(",", ""))


def allowed() -> dict[float, list[str]]:
    N = m2_numbers.load()
    ok: dict[float, list[str]] = {}
    for k, v in N.v.items():
        for tok in NUM.findall(str(v)):
            ok.setdefault(as_num(tok), []).append(k)
    tq = trace_quotes()
    for k in ("gt", "tool", "a_answer", "d_answer"):
        ok.setdefault(float(tq[k]), []).append(f"trace.{k}")
    for k in ("a_text", "d_first", "d_last", "caption"):
        for tok in NUM.findall(str(tq[k])):
            ok.setdefault(as_num(tok), []).append(f"trace.{k}")
    ok.setdefault(float(tq["rate"]) * 100, []).append("trace.rate")
    return ok


def pptx_texts(path: Path) -> list[tuple[str, str]]:
    out = []

    def walk(shapes, slide_no):
        for sh in shapes:
            if sh.shape_type == 6:  # group
                walk(sh.shapes, slide_no)
            if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
                for p in sh.text_frame.paragraphs:
                    t = "".join(r.text for r in p.runs)
                    if t.strip():
                        out.append((f"slide {slide_no} / {sh.name}", t))
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    for c in row.cells:
                        if c.text.strip():
                            out.append((f"slide {slide_no} / {sh.name} (table)", c.text))

    for i, s in enumerate(Presentation(path).slides, 1):
        walk(s.shapes, i)
    return out


def check(source: str, items: list[tuple[str, str]], ok: dict, words: bool) -> tuple[list, list]:
    rows, bad = [], []
    for where, text in items:
        found = [(m.group(1), as_num(m.group(1))) for m in NUM.finditer(text)]
        if words:
            found += [(m.group(1), float(WORDS[m.group(1).lower()])) for m in WORD.finditer(text)]
        for tok, val in found:
            if where.startswith("slide ") and source != "script" and "slide number" in where:
                match = "slide number"
            elif val in ok:
                match = ", ".join(sorted(set(ok[val]))[:4])
            elif val in DESIGN:
                match = "design: " + DESIGN[val]
            else:
                match = None
            i = text.find(tok)
            ctx = text[max(0, i - 40): i + len(tok) + 40].replace("\n", " ").replace("|", "/")
            rows.append((source, where, tok, ctx, match or "UNMATCHED"))
            if match is None:
                bad.append(rows[-1])
    return rows, bad


def main() -> int:
    ok = allowed()
    sc = script_sections()
    sources = {
        "poster": (pptx_texts(OUT / "poster_m2.pptx"), False),
        "slides": (pptx_texts(OUT / "slides_m2.pptx"), False),
        "script": ([(f"slide {k}", v["text"]) for k, v in sorted(sc.items())], True),
    }
    all_rows, all_bad = [], []
    for name, (items, words) in sources.items():
        rows, bad = check(name, items, ok, words)
        all_rows += rows
        all_bad += bad
        print(f"{name}: {len(rows)} numbers checked, {len(bad)} unmatched")
    lines = ["# Number check (poster, slides, video script)", "",
             "Generated by presentation/m2/check_numbers.py. 'design:' entries are constants from the proposal, config "
             "or DECISIONS.md; every other match names the m2_numbers key (source in numbers_used.md) or the logged "
             "trace episode.", "", "| source | where | number | context | matched |", "|---|---|---|---|---|"]
    lines += [f"| {s} | {w} | {t} | {c} | {m} |" for s, w, t, c, m in all_rows]
    (OUT / "number_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for r in all_bad:
        print("UNMATCHED", r)
    return 1 if all_bad else 0


if __name__ == "__main__":
    sys.exit(main())
