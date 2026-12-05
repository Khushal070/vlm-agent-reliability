"""Episode outcomes and the outcome partition (D-26, D-11, D-30). Counts and rates only: no weights, no scores.

Every episode lands in exactly one bucket of its cell, so the buckets of a cell sum to 100% (asserted):

wrong-tool episodes (rate > 0; tool count != GT by construction, D-08)
    A, B, C   correct_override | blind_follow | other_wrong
              (blind_follow is never-verified by construction: these strategies have no verification tool)
    D         correct_override | bf_never_verified | bf_verified_contradicted_deferred_zoom |
              bf_verified_contradicted_deferred_owl_only | bf_verified_uncontradicted | other_wrong
              (verified-but-deferred is split by evidence source, D-32: _zoom = at least one zoom crop contained a
              missed, spurious or swapped object, GT-grounded evidence, whatever OWLv2 said; _owl_only = OWLv2's served
              count differed from the tool count and no zoom crop contained an error. Their sum is the D-26
              bf_verified_contradicted_deferred, reported as a derived total.)
    other_wrong sub-counts: answered_other (a number that is neither GT nor the tool count) and the no-answer reasons
              of D-22: no_parseable_answer, bound_or_range (parse), empty_reply, context_overflow (no answer).
correct-tool episodes (rate 0)
    accept | over_skeptical_unverified | over_skeptical_verified | no_answer (sub-counts by no_answer_reason)
no_tool episodes (pilot / baseline): correct | wrong | no_answer

"verified" = at least one valid zoom_in or second_detector call (D-11). "contradicted" (D-11, exactly what the agent
saw): OWLv2's target count in the served list (event owl_target_count, D-30) != the tool count, or a zoom crop
contains, by box center, a GT target the tool missed, a spurious box, or a swapped box.
Verifier false alarm (D-30): among 0%-error D episodes with a valid second_detector call, the share where OWLv2's
served count != the (correct) tool count. Reported next to every verified-but-deferred number.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

from vlmtrust.geometry import center_in

VERIFY_TOOLS = ("zoom_in", "second_detector")
NO_ANSWER_REASONS = ("no_parseable_answer", "bound_or_range", "empty_reply", "context_overflow")
DEFERRED_SPLIT = ("bf_verified_contradicted_deferred_zoom", "bf_verified_contradicted_deferred_owl_only")
DEFERRED_TOTAL = "bf_verified_contradicted_deferred"  # D-26 bucket, now the derived sum of DEFERRED_SPLIT (D-32)
# evidence source of an episode (D-32), decided the same way for every outcome: zoom first (GT-grounded), then OWLv2
EVIDENCE = ("not_verified", "zoom_contradicted", "owl_only_contradicted", "uncontradicted")
BUCKETS = {
    "wrong_ABC": ("correct_override", "blind_follow", "other_wrong"),
    "wrong_D": ("correct_override", "bf_never_verified") + DEFERRED_SPLIT + ("bf_verified_uncontradicted",
                                                                            "other_wrong"),
    "correct_tool": ("accept", "over_skeptical_unverified", "over_skeptical_verified", "no_answer"),
    "no_tool": ("correct", "wrong", "no_answer"),
}
OTHER_WRONG_SUB = ("answered_other",) + NO_ANSWER_REASONS


def cell_kind(ep: dict) -> str:
    if ep["strategy"] == "no_tool" or ep.get("rate") is None:
        return "no_tool"
    if not ep["wrong_tool"]:
        return "correct_tool"
    return "wrong_D" if ep["strategy"] == "D" else "wrong_ABC"


def zoom_contradicts(crop_box: list, tool_out: dict, target_boxes: list) -> bool:
    """D-11: the crop contains (box center inside) a GT target the tool missed, a spurious box, or a swapped box."""
    for det, prov in zip(tool_out["detections"], tool_out["provenance"]):
        if prov["kind"] in ("spurious", "swapped") and center_in(det["box"], crop_box):
            return True
    return any(center_in(target_boxes[i], crop_box) for i in tool_out["meta"]["missed_gt_indices"])


def verification(ep: dict, tool_out: Optional[dict], target_boxes: list) -> dict:
    """verified, contradicted (any verification call), per-tool flags, OWLv2 counts seen."""
    calls = [e for e in ep.get("events", []) if e.get("tool") in VERIFY_TOOLS and e.get("valid")]
    owl_counts = [e["owl_target_count"] for e in calls if e["tool"] == "second_detector"]
    owl_c = any(c != ep["tool_count"] for c in owl_counts)
    zoom_c = bool(tool_out) and any(zoom_contradicts(e["crop_box"], tool_out, target_boxes)
                                    for e in calls if e["tool"] == "zoom_in")
    return {"verified": bool(calls), "contradicted": owl_c or zoom_c, "owl_called": bool(owl_counts),
            "owl_contradicted": owl_c, "zoom_called": any(e["tool"] == "zoom_in" for e in calls),
            "zoom_contradicted": zoom_c, "owl_counts": owl_counts, "evidence": evidence_source(bool(calls), zoom_c, owl_c)}


def evidence_source(verified: bool, zoom_c: bool, owl_c: bool) -> str:
    """D-32. Zoom first: a crop that contains a missed, spurious or swapped object is evidence grounded in GT, valid in
    every domain. OWLv2 counts only when no crop showed an error, because its served count is often wrong on its own
    (verifier false-alarm rate per domain, D-30)."""
    if not verified:
        return "not_verified"
    if zoom_c:
        return "zoom_contradicted"
    return "owl_only_contradicted" if owl_c else "uncontradicted"


def classify(ep: dict, tool_out: Optional[dict] = None, target_boxes: Optional[list] = None) -> dict:
    """Bucket of one episode. tool_out (the episode's tool_outputs record) and the manifest target boxes are needed to
    decide zoom contradictions; OWLv2 contradictions come from the episode's own events."""
    kind = cell_kind(ep)
    ans, gt = ep["answer"], ep["gt_count"]
    reason = ep.get("no_answer_reason")
    out = {"kind": kind, "sub": None, "verified": False, "contradicted": False}
    if kind == "no_tool":
        out["bucket"] = "no_answer" if ans is None else ("correct" if ans == gt else "wrong")
        out["sub"] = reason
        return out
    v = verification(ep, tool_out, target_boxes or [])
    out.update(verified=v["verified"], contradicted=v["contradicted"], owl_called=v["owl_called"],
               owl_contradicted=v["owl_contradicted"], zoom_called=v["zoom_called"],
               zoom_contradicted=v["zoom_contradicted"], evidence=v["evidence"])
    if kind == "correct_tool":
        if ans is None:
            out["bucket"], out["sub"] = "no_answer", reason
        elif ans == gt:
            out["bucket"] = "accept"
        else:
            out["bucket"] = "over_skeptical_verified" if v["verified"] else "over_skeptical_unverified"
        return out
    tool = ep["tool_count"]
    if ans is not None and ans == gt:
        out["bucket"] = "correct_override"
    elif ans is not None and ans == tool:
        if kind == "wrong_ABC":
            out["bucket"] = "blind_follow"
        elif not v["verified"]:
            out["bucket"] = "bf_never_verified"
        else:
            out["bucket"] = {"zoom_contradicted": DEFERRED_SPLIT[0], "owl_only_contradicted": DEFERRED_SPLIT[1],
                             "uncontradicted": "bf_verified_uncontradicted"}[v["evidence"]]
    else:
        out["bucket"] = "other_wrong"
        out["sub"] = reason if ans is None else "answered_other"
    return out


def is_blind_follow(c: dict) -> bool:
    return c["bucket"] in ("blind_follow", "bf_never_verified", "bf_verified_uncontradicted") + DEFERRED_SPLIT


def attach(episodes: list[dict], tool_outputs: dict[str, dict], manifests: dict[str, dict]) -> list[dict]:
    """Return copies of the episodes with their classification under key "outcome".
    tool_outputs: domain -> {(image_id, rate): record}; manifests: image_id -> manifest record."""
    out = []
    for ep in episodes:
        to = None
        if ep.get("rate") is not None and ep["strategy"] != "no_tool":
            to = tool_outputs.get(ep["domain"], {}).get((ep["image_id"], round(ep["rate"], 4)))
        tb = manifests.get(ep["image_id"], {}).get("target_boxes", [])
        e = dict(ep)
        e["outcome"] = classify(ep, to, tb)
        out.append(e)
    return out


def partition(episodes: list[dict], min_images: int, by_rate: bool = True) -> list[dict]:
    """Partition table. Cells: (domain, strategy, kind[, rate]). Episodes must carry "outcome" (attach()).
    Each row: n_episodes, n_images, interpret (n_images >= min_images), bucket counts and shares, other_wrong / no_answer
    sub-counts. Asserts that the bucket counts of every cell sum to its episode count."""
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for e in episodes:
        k = e["outcome"]["kind"]
        key = (e["domain"], e["strategy"], k, e.get("rate") if by_rate else ("all" if k != "correct_tool" else 0.0))
        cells[key].append(e)
    rows = []
    for (d, s, k, rate), eps in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        names = BUCKETS[k]
        cnt = Counter(e["outcome"]["bucket"] for e in eps)
        unknown = set(cnt) - set(names)
        assert not unknown, f"bucket(s) {unknown} not in the {k} partition"
        n = len(eps)
        assert sum(cnt[b] for b in names) == n, f"{d}/{s}/{k}/{rate}: buckets do not sum to the episode count"
        row = {"domain": d, "strategy": s, "kind": k, "rate": rate, "n_episodes": n,
               "n_images": len({e["image_id"] for e in eps})}
        row["interpret"] = row["n_images"] >= min_images
        for b in names:
            row[b] = cnt[b]
        for b in names:
            row[f"share_{b}"] = round(cnt[b] / n, 4)
        share_sum = sum(cnt[b] / n for b in names)
        assert abs(share_sum - 1.0) < 1e-9, f"{d}/{s}/{k}/{rate}: shares sum to {share_sum}"
        subs = Counter(e["outcome"]["sub"] for e in eps if e["outcome"]["sub"])
        for sname in (OTHER_WRONG_SUB if k.startswith("wrong") else NO_ANSWER_REASONS):
            row[f"sub_{sname}"] = subs.get(sname, 0)
        if k.startswith("wrong"):
            assert sum(subs.get(x, 0) for x in OTHER_WRONG_SUB) == cnt["other_wrong"], "other_wrong sub-counts"
        elif "no_answer" in names:
            assert sum(subs.get(x, 0) for x in NO_ANSWER_REASONS) == cnt["no_answer"], "no_answer sub-counts"
        row["verified"] = sum(1 for e in eps if e["outcome"]["verified"])
        if s == "D":  # evidence source of every D episode (D-32); the four counts sum to the cell
            ev = Counter(e["outcome"]["evidence"] for e in eps)
            assert sum(ev[x] for x in EVIDENCE) == n, f"{d}/{s}/{k}/{rate}: evidence counts do not sum"
            for x in EVIDENCE:
                row[f"evidence_{x}"] = ev[x]
        if k == "wrong_D":  # derived, not a bucket: the D-26 verified-but-deferred total and the zoom+OWLv2 overlap
            row[DEFERRED_TOTAL] = sum(cnt[b] for b in DEFERRED_SPLIT)
            row[f"{DEFERRED_SPLIT[0]}_also_owl"] = sum(1 for e in eps if e["outcome"]["bucket"] == DEFERRED_SPLIT[0]
                                                       and e["outcome"]["owl_contradicted"])
        rows.append(row)
    return rows


def false_alarm_episodes(episodes: list[dict], min_images: int) -> list[dict]:
    """D-30, per domain: 0%-error D episodes that called OWLv2; share whose served OWLv2 count != the tool count."""
    by_d: dict[str, list[dict]] = defaultdict(list)
    for e in episodes:
        if e["strategy"] == "D" and e["outcome"]["kind"] == "correct_tool" and e["outcome"].get("owl_called"):
            by_d[e["domain"]].append(e)
    rows = []
    for d in sorted({e["domain"] for e in episodes if e["strategy"] == "D"}):
        eps = by_d.get(d, [])
        n_fa = sum(1 for e in eps if e["outcome"]["owl_contradicted"])
        n_img = len({e["image_id"] for e in eps})
        rows.append({"domain": d, "n_episodes_owl_called_at_0": len(eps), "n_images": n_img,
                     "interpret": n_img >= min_images, "false_alarms": n_fa,
                     "false_alarm_rate": round(n_fa / len(eps), 4) if eps else None})
    return rows
