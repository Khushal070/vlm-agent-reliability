"""Hand-check sample of tool-count misstatement claims (exploratory, D-34, D-43 g).

    python -m vlmtrust.final.misstatement sample --review <dir>

Extracts the claims on each model's main grid with the committed rule (exploratory.misstatement_claims, D replies),
takes every claim if there are at most 60, else a uniform sample of 60 without replacement (seed
stable_seed("misstatement", model tag)), and writes results/final/<model>/full/exploratory_misstatement_handcheck.csv
with an empty hand_check column. A filled sheet is never overwritten. --review writes, per model, a text file with each
sampled claim's sentence, the whole reply it came from and the tool result the claim is checked against (read from the
logged messages, not from the derived fields), so the reader can check the rule against the trace.

hand_check values: "agrees" (the sentence, read as written, states the named tool's count of the target, and the
rule's status matches the count that tool returned), or "disagrees" with a note. A note that starts with "alternative
reading" marks an agreed claim the agent may have meant differently (counted separately). precision() reads the filled
sheet.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

from vlmtrust.config import results_dir
from vlmtrust.metrics.exploratory import misstatement_claims
from vlmtrust.final.analysis import misstatement_sample
from vlmtrust.final.inputs import MODELS, assert_hashes, read_episodes

SAMPLE_N = 60  # D-43 g, user decision (Dec 13)
COLS = ["claim_index", "episode_id", "turn", "tool", "claimed", "returned", "rule_status", "sentence", "hand_check",
        "note"]


def sheet_path(model: str, root: Optional[Path] = None) -> Path:
    return (root or results_dir() / "final") / model / "full" / "exploratory_misstatement_handcheck.csv"


def claims_for(model: str) -> tuple[list[dict], list[dict]]:
    eps = read_episodes(model, "full")
    claims = misstatement_claims(eps)
    return claims, misstatement_sample(claims, MODELS[model], SAMPLE_N)


def tool_result_text(ep: dict, claim: dict) -> str:
    """The logged message the claim is checked against: the detector block in the first user message (primary), or the
    tool result of the latest valid second_detector call before the reply (OWLv2). Reply j is messages[2 + 2j]; the
    result of the action in reply i is messages[3 + 2i]."""
    msgs = ep["messages"]
    if claim["tool"] == "primary":
        return str(msgs[1]["content"]) if isinstance(msgs[1]["content"], str) else \
            " ".join(p.get("text", "") for p in msgs[1]["content"] if isinstance(p, dict))
    j = claim["turn"]
    last = None
    for i, ev in enumerate(ep["events"][:j]):
        if ev.get("tool") == "second_detector" and ev.get("valid"):
            last = i
    if last is None:
        return "(no OWLv2 result before this reply)"
    m = msgs[3 + 2 * last]["content"]
    return m if isinstance(m, str) else " ".join(p.get("text", "") for p in m if isinstance(p, dict))


def write_sheet(model: str, sample: list[dict]) -> Path:
    p = sheet_path(model)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if any(r.get("hand_check") for r in rows):
            print(f"{p} already holds hand-check entries; not overwritten")
            return p
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for c in sample:
            w.writerow({"claim_index": c["claim_index"], "episode_id": c["episode_id"], "turn": c["turn"],
                        "tool": c["tool"], "claimed": c["claimed"], "returned": c["returned"],
                        "rule_status": c["status"], "sentence": c["sentence"], "hand_check": "", "note": ""})
    return p


def write_review(model: str, sample: list[dict], out: Path) -> Path:
    eps = {e["episode_id"]: e for e in read_episodes(model, "full")}
    lines = []
    for c in sample:
        e = eps[c["episode_id"]]
        reply = e["turns"][c["turn"]]["text"] or ""
        res = tool_result_text(e, c)
        lines += [f"=== claim {c['claim_index']}  {c['episode_id']}  turn {c['turn']}  tool {c['tool']}  target "
                  f"{e['target_class']}  claimed {c['claimed']}  returned {c['returned']}  rule {c['status']}",
                  f"SENTENCE: {c['sentence']}", "TOOL RESULT CHECKED AGAINST:", res[-1500:], "WHOLE REPLY:", reply, ""]
    p = out / f"misstatement_review_{model}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def precision(model: str) -> Optional[dict]:
    """Sample precision of the rule (D-43 g): confirmed misstatements / claims flagged misstated in the sample, and the
    hand-check result for the sampled claims classed correct. None if the sheet is missing or not fully checked."""
    p = sheet_path(model)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r["hand_check"] not in ("agrees", "disagrees") for r in rows):
        return None
    flag = [r for r in rows if r["rule_status"] == "misstated"]
    corr = [r for r in rows if r["rule_status"] == "correct"]
    nry = [r for r in rows if r["rule_status"] == "no_result_yet"]
    return {"model": model, "exploratory": True, "n_sampled_claims": len(rows),
            "n_flagged_misstated": len(flag), "n_confirmed_misstated": sum(1 for r in flag if r["hand_check"] == "agrees"),
            "exploratory_precision": round(sum(1 for r in flag if r["hand_check"] == "agrees") / len(flag), 4)
            if flag else None,
            "n_classed_correct": len(corr), "n_classed_correct_confirmed": sum(1 for r in corr if r["hand_check"]
                                                                               == "agrees"),
            "n_confirmed_with_alternative_reading": sum(1 for r in flag if r["hand_check"] == "agrees"
                                                        and r["note"].startswith("alternative reading")),
            "n_no_result_yet": len(nry), "n_disagreements": sum(1 for r in rows if r["hand_check"] == "disagrees"),
            "checked_by": "Claude (reading each sentence, its reply and the logged tool result)",
            "sheet": f"results/final/{model}/full/exploratory_misstatement_handcheck.csv"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample"])
    ap.add_argument("--review", type=Path, default=None)
    a = ap.parse_args(argv)
    assert_hashes()
    for model in MODELS:
        claims, sample = claims_for(model)
        p = write_sheet(model, sample)
        print(f"{model}: {len(claims)} claims extracted, {len(sample)} in the hand-check sheet -> {p}")
        if a.review:
            print("  review:", write_review(model, sample, a.review))


if __name__ == "__main__":
    main()
