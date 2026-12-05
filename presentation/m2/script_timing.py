"""Recompute the per-slide timings and the word-count table in video_script.md.

Timings are cumulative words at 148 words per minute (a normal reading pace; the target is 3:40 and the hard limit
4:00, task_m2_poster.md). Re-run after any wording change: python presentation/m2/script_timing.py
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "video_script.md"
WPM = 148
LIMIT_S = 240

BLOCK = re.compile(r"<!-- slide (\d+) \| [\d:]+-[\d:]+ -->\n## (Slide \d+: [^(\n]+?) \([\d:]+-[\d:]+\)\n\n(.*?)"
                   r"(?=\n<!-- slide|\n## Word counts|\Z)", re.S)


def fmt(t: int) -> str:
    return f"{t // 60}:{t % 60:02d}"


def retime() -> list[tuple]:
    s = SCRIPT.read_text(encoding="utf-8")
    s = s.split("\n## Word counts")[0].rstrip() + "\n"
    blocks = list(BLOCK.finditer(s))
    assert [int(b.group(1)) for b in blocks] == [1, 2, 3, 4, 5, 6], "expected 6 slide blocks"
    cum, rows, out, pos = 0, [], [], 0
    for b in blocks:
        k, head, body = int(b.group(1)), b.group(2), b.group(3).rstrip()
        words = len(body.split())
        t0 = round(cum * 60 / WPM)
        cum += words
        t1 = round(cum * 60 / WPM)
        out += [s[pos:b.start()], f"<!-- slide {k} | {fmt(t0)}-{fmt(t1)} -->\n## {head} ({fmt(t0)}-{fmt(t1)})\n\n{body}\n"]
        pos = b.end()
        rows.append((k, head.split(": ", 1)[1], fmt(t0), fmt(t1), t1 - t0, words))
    out.append(s[pos:])
    s = "".join(out).rstrip() + "\n"
    total_s = sum(r[4] for r in rows)
    assert total_s < LIMIT_S, f"script runs {fmt(total_s)}, limit {fmt(LIMIT_S)}"
    for bad in ("—", "–"):
        assert bad not in s, "em or en dash in script"
    table = ["", "## Word counts", "", f"Timings above are cumulative words at {WPM} words per minute.", "",
             "| slide | section | start | end | seconds | words |", "|---|---|---|---|---|---|"]
    table += [f"| {k} | {h} | {a} | {e} | {d} | {w} |" for k, h, a, e, d, w in rows]
    table.append(f"| total | | 0:00 | {rows[-1][3]} | {total_s} | {sum(r[5] for r in rows)} |")
    SCRIPT.write_text(s + "\n".join(table) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    for r in retime():
        print(r)
