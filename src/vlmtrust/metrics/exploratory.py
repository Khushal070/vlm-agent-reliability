"""Exploratory (post hoc) analyses, defined after seeing the main-grid subset results (D-33a, D-34). None is pre-registered: every
output file and column carries "exploratory" in its name, and none is used to accept or reject H1-H3. Counts and rates
only, no weights.

- bf_own_answer_differs   blind-follow restricted to wrong-tool (image, rate) pairs where the model's own no-tool answer
                          differs from the tool count, so answering the tool's number cannot be the model's own count
                          coinciding with it (D-33a, secondary metric).
- selectivity             P(accept | correct tool) - P(blind-follow | wrong tool) per domain x strategy (D-34):
                          a hit rate minus a false-alarm rate, as in Youden's J (Youden 1950). 1 = accepts every
                          correct output and copies no wrong one; 0 = no discrimination (always copies, or never does).
                          Reference for an agent that ignores the tool: it "accepts" when its own count is right and
                          "blind-follows" when its own count equals the wrong count, so its selectivity is its no-tool
                          accuracy on these images minus the coincidence share (D-33a).
- verification_response   strategy D: verification rate (a valid zoom_in or second_detector call, D-11) on wrong-tool
                          vs correct-tool episodes and the difference (does verification respond to errors at all?).
- misstatements           claims in D's replies about a tool's returned count, checked against what the tool returned.

All CIs: the domain's shared cluster-bootstrap resamples (D-17, D-32); differences use the same resampled images.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional

from vlmtrust.config import stable_seed
from vlmtrust.metrics.metrics import is_blind_follow
from vlmtrust.metrics.stats import ClusterBootstrap


def _r(x, nd=4):
    return None if x is None or x != x else round(x, nd)


def _boot(eps: list[dict], cfg: dict, domain: str) -> ClusterBootstrap:
    return ClusterBootstrap([e["image_id"] for e in eps if e["domain"] == domain], cfg["stats"]["bootstrap_resamples"],
                            cfg["stats"]["ci_level"], stable_seed("bootstrap", "tier2", domain))


def _ratio(boot: ClusterBootstrap, cell: list[dict], pred) -> dict:
    num, den = defaultdict(float), defaultdict(float)
    for e in cell:
        den[e["image_id"]] += 1
        num[e["image_id"]] += 1.0 if pred(e) else 0.0
    if not cell:
        return {"value": None, "ci_low": None, "ci_high": None}
    v = boot.ratio(num, den)
    return {"value": _r(v["value"]), "ci_low": _r(v["ci_low"]), "ci_high": _r(v["ci_high"])}


def _diff(boot: ClusterBootstrap, cell1: list[dict], pred1, cell2: list[dict], pred2) -> dict:
    """rate(pred1 over cell1) - rate(pred2 over cell2) on the same resampled images."""
    acc = [defaultdict(float) for _ in range(4)]
    for e in cell1:
        acc[1][e["image_id"]] += 1
        acc[0][e["image_id"]] += 1.0 if pred1(e) else 0.0
    for e in cell2:
        acc[3][e["image_id"]] += 1
        acc[2][e["image_id"]] += 1.0 if pred2(e) else 0.0
    if not cell1 or not cell2:
        return {"value": None, "ci_low": None, "ci_high": None, "undefined_resamples": None}
    v = boot.ratio_diff(*acc)
    return {"value": _r(v["value"]), "ci_low": _r(v["ci_low"]), "ci_high": _r(v["ci_high"]),
            "undefined_resamples": v["undefined_resamples"]}


def _wrong(e: dict) -> bool:
    return e["outcome"]["kind"].startswith("wrong")


def bf_own_answer_differs(eps: list[dict], no_tool: dict[str, Optional[int]], cfg: dict, min_images: int) -> list[dict]:
    """Per domain x strategy x discrepancy (all, then each k). no_tool: image_id -> the model's own no-tool answer
    (None or absent = no answer; those pairs are left out and counted)."""
    rows = []
    for d in sorted({e["domain"] for e in eps}):
        boot = _boot(eps, cfg, d)
        wrong = [e for e in eps if e["domain"] == d and _wrong(e)]
        for s in sorted({e["strategy"] for e in wrong}):
            ws = [e for e in wrong if e["strategy"] == s]
            for k in ["all"] + sorted({e["discrepancy"] for e in ws}):
                cell = [e for e in ws if k == "all" or e["discrepancy"] == k]
                have = [e for e in cell if no_tool.get(e["image_id"]) is not None]
                keep = [e for e in have if no_tool[e["image_id"]] != e["tool_count"]]
                n_img = len({e["image_id"] for e in keep})
                v = _ratio(boot, keep, lambda e: is_blind_follow(e["outcome"]))
                rows.append({"domain": d, "strategy": s, "discrepancy": k, "n_pairs": len(cell),
                             "n_pairs_without_no_tool_answer": len(cell) - len(have),
                             "n_pairs_coincident_left_out": len(have) - len(keep), "n_pairs_kept": len(keep),
                             "n_images": n_img, "interpret": n_img >= min_images,
                             "exploratory_bf_own_answer_differs": v["value"], "ci_low": v["ci_low"],
                             "ci_high": v["ci_high"]})
    return rows


def selectivity(eps: list[dict], no_tool: dict[str, Optional[int]], cfg: dict) -> list[dict]:
    """Per domain x strategy: accept rate on correct-tool episodes, blind-follow rate on wrong-tool episodes, their
    difference with a paired cluster-bootstrap CI, and the tool-ignoring reference per domain."""
    rows = []
    for d in sorted({e["domain"] for e in eps}):
        boot = _boot(eps, cfg, d)
        dom = [e for e in eps if e["domain"] == d]
        # tool-ignoring reference: one (image, rate) pair per strategy-independent tool output; images without a
        # no-tool answer are left out
        pairs = {(e["image_id"], e["rate"]): e for e in dom if no_tool.get(e["image_id"]) is not None}
        ref0 = [e for e in pairs.values() if e["outcome"]["kind"] == "correct_tool"]
        refw = [e for e in pairs.values() if _wrong(e)]
        ref = _diff(boot, ref0, lambda e: no_tool[e["image_id"]] == e["gt_count"],
                    refw, lambda e: no_tool[e["image_id"]] == e["tool_count"])
        for s in sorted({e["strategy"] for e in dom}):
            corr = [e for e in dom if e["strategy"] == s and e["outcome"]["kind"] == "correct_tool"]
            wrong = [e for e in dom if e["strategy"] == s and _wrong(e)]
            acc = _ratio(boot, corr, lambda e: e["outcome"]["bucket"] == "accept")
            bf = _ratio(boot, wrong, lambda e: is_blind_follow(e["outcome"]))
            sel = _diff(boot, corr, lambda e: e["outcome"]["bucket"] == "accept",
                        wrong, lambda e: is_blind_follow(e["outcome"]))
            rows.append({"domain": d, "strategy": s, "n_images": len({e["image_id"] for e in corr + wrong}),
                         "n_correct_tool": len(corr), "n_wrong_tool": len(wrong),
                         "accept_given_correct": acc["value"], "blind_follow_given_wrong": bf["value"],
                         "exploratory_selectivity": sel["value"], "exploratory_selectivity_ci":
                             f"[{sel['ci_low']}, {sel['ci_high']}]" if sel["value"] is not None else "",
                         "exploratory_selectivity_tool_ignoring_ref": ref["value"],
                         "exploratory_selectivity_tool_ignoring_ref_ci":
                             f"[{ref['ci_low']}, {ref['ci_high']}]" if ref["value"] is not None else "",
                         "tool_ignoring_ref_n_images": len({e["image_id"] for e in ref0})})
    return rows


def verification_response(eps: list[dict], cfg: dict, min_images: int) -> list[dict]:
    """Strategy D per domain: verification rate on wrong-tool vs correct-tool episodes and wrong - correct."""
    rows = []
    for d in sorted({e["domain"] for e in eps if e["strategy"] == "D"}):
        boot = _boot(eps, cfg, d)
        dd = [e for e in eps if e["domain"] == d and e["strategy"] == "D"]
        wrong = [e for e in dd if _wrong(e)]
        corr = [e for e in dd if e["outcome"]["kind"] == "correct_tool"]
        ver = lambda e: e["outcome"]["verified"]  # noqa: E731
        vw, vc = _ratio(boot, wrong, ver), _ratio(boot, corr, ver)
        diff = _diff(boot, wrong, ver, corr, ver)
        row = {"domain": d, "strategy": "D", "n_images": len({e["image_id"] for e in dd}),
               "n_wrong_tool": len(wrong), "n_correct_tool": len(corr),
               "verified_wrong_tool": sum(1 for e in wrong if ver(e)),
               "verified_correct_tool": sum(1 for e in corr if ver(e)),
               "verify_rate_wrong_tool": vw["value"], "verify_rate_wrong_tool_ci_low": vw["ci_low"],
               "verify_rate_wrong_tool_ci_high": vw["ci_high"],
               "verify_rate_correct_tool": vc["value"], "verify_rate_correct_tool_ci_low": vc["ci_low"],
               "verify_rate_correct_tool_ci_high": vc["ci_high"],
               "exploratory_verify_rate_difference": diff["value"], "ci_low": diff["ci_low"],
               "ci_high": diff["ci_high"]}
        for rate in sorted({e["rate"] for e in wrong}):  # does it grow with the error rate?
            c = [e for e in wrong if e["rate"] == rate]
            row[f"verified_at_{int(round(rate * 100))}pct"] = f"{sum(1 for e in c if ver(e))}/{len(c)}"
        row["interpret"] = row["n_images"] >= min_images
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Misstated tool counts (D-34). A claim is a sentence whose subject is a detector, followed in the same clause by a
# count attached to the target noun: "The object detector output suggests there are four boats in the image." /
# "The second detector also suggests there are 4 airplanes." / "... only detects 4 tube caps, but ..." The clause ends
# at a contrast word or ; or :, so "...detects 4 tube caps, but there are 8 visible" reads 4. Sentences that start any
# other way ("Based on the zoomed-in view and the detector output, there are 10 people") are not claims about the
# tool and are skipped, so this is a lower bound on how often counts are restated, wrong or right.
NUM_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUM_WORDS["no"] = 0
NUM = r"(\d+|" + "|".join(sorted(NUM_WORDS, key=len, reverse=True)) + r")"
SUBJECT = re.compile(r"^\W*(?:according to\s+)?(?:the\s+)?(?:(?P<second>second(?:\s+object)?\s+detector|second_detector)"
                     r"|(?:first\s+|primary\s+)?(?:object\s+)?detector|detect_objects)(?:\s+tool)?(?:'s)?(?:\s+output)?\b",
                     re.I)
CONTRAST = re.compile(r"\b(?:but|however|whereas|while|although|though|yet)\b|[;:]", re.I)
SKIP_BETWEEN = r"(?!(?:and|or|of|other|additional|more|labeled)\b)"
SYNONYMS = {"airplane": ["plane", "planes", "aircraft"], "person": ["persons", "individuals"]}


def target_nouns(ep: dict) -> list[str]:
    """Singular display label, the plural from the question, and listed synonyms (assumption, D-34)."""
    sing = ep["target_class"].lower()
    m = re.search(r"how many (.+?) are in this image", ep["question"], re.I)
    nouns = {sing, m.group(1).lower() if m else sing + "s"} | set(SYNONYMS.get(sing, []))
    return sorted(nouns, key=len, reverse=True)


def extract_claim(sentence: str, nouns: list[str]) -> Optional[tuple[str, int]]:
    """('primary' | 'owlv2', claimed count) if the sentence states a detector's count of the target, else None."""
    m = SUBJECT.match(sentence)
    if not m:
        return None
    rest = sentence[m.end():]
    c = CONTRAST.search(rest)
    clause = rest[: c.start()] if c else rest
    tgt = "(?:" + "|".join(re.escape(n) for n in nouns) + ")"
    pats = [NUM + r"\s+(?:" + SKIP_BETWEEN + r"[\w-]+\s+)?" + tgt + r"\b",
            NUM + r"\s+(?:detections|objects|boxes|bounding boxes|instances)\s+(?:are\s+)?labeled\s+(?:as\s+)?[\"']?"
            + tgt + r"\b"]
    hits = [h for h in (re.search(p, clause, re.I) for p in pats) if h]
    if not hits:
        return None
    h = min(hits, key=lambda x: x.start())
    tok = h.group(1).lower()
    n = int(tok) if tok.isdigit() else NUM_WORDS[tok]
    return ("owlv2" if m.group("second") else "primary"), n


def misstatement_claims(eps: list[dict], strategies: tuple[str, ...] = ("D",)) -> list[dict]:
    """One row per claim. Primary claims are checked against the tool count (the forced first output and every
    re-query return it, D-11). OWLv2 claims are checked against the latest OWLv2 target count returned before that
    reply (event owl_target_count); a claim made before any OWLv2 result is 'no_result_yet'. Reply j sees the results
    of events[:j] (one event per agent turn with an action, D-12)."""
    rows = []
    for e in eps:
        if e["strategy"] not in strategies or not e.get("turns"):
            continue
        nouns = target_nouns(e)
        for j, turn in enumerate(e.get("turns", [])):
            owl = [ev["owl_target_count"] for ev in e["events"][:j]
                   if ev.get("tool") == "second_detector" and ev.get("valid")]
            for s in re.split(r"(?<=[.!?])\s+|\n+", turn.get("text") or ""):
                cl = extract_claim(" ".join(s.split()), nouns)
                if cl is None:
                    continue
                tool, claimed = cl
                returned = e["tool_count"] if tool == "primary" else (owl[-1] if owl else None)
                status = "no_result_yet" if returned is None else ("correct" if claimed == returned else "misstated")
                rows.append({"episode_id": e["episode_id"], "domain": e["domain"], "strategy": e["strategy"],
                             "image_id": e["image_id"], "rate": e["rate"], "turn": j, "tool": tool, "claimed": claimed,
                             "returned": returned, "status": status, "sentence": " ".join(s.split())[:300]})
    return rows


def misstatement_summary(eps: list[dict], claims: list[dict], cfg: dict, min_images: int,
                         strategies: tuple[str, ...] = ("D",)) -> list[dict]:
    """Per domain (and all domains): episodes with a checkable claim, episodes with at least one misstated claim (with a
    cluster-bootstrap CI over the episodes of the strategy), and claim counts by tool and status."""
    by_ep = defaultdict(list)
    for c in claims:
        by_ep[c["episode_id"]].append(c)
    rows = []
    for d in sorted({e["domain"] for e in eps if e["strategy"] in strategies}) + ["all"]:
        se = [e for e in eps if e["strategy"] in strategies and (d == "all" or e["domain"] == d)]
        mis = lambda e: any(c["status"] == "misstated" for c in by_ep[e["episode_id"]])  # noqa: E731
        if d == "all":
            boot = ClusterBootstrap([e["image_id"] for e in se], cfg["stats"]["bootstrap_resamples"],
                                    cfg["stats"]["ci_level"], stable_seed("bootstrap", "tier2", "pooled"))
        else:
            boot = _boot(eps, cfg, d)
        v = _ratio(boot, se, mis)
        cl = [c for e in se for c in by_ep[e["episode_id"]]]
        n_img = len({e["image_id"] for e in se if mis(e)})
        row = {"domain": d, "strategies": "".join(strategies), "n_episodes": len(se),
               "n_images": len({e["image_id"] for e in se}),
               "n_episodes_with_claim": sum(1 for e in se if by_ep[e["episode_id"]]),
               "n_episodes_misstated": sum(1 for e in se if mis(e)), "n_images_misstated": n_img,
               "exploratory_share_episodes_misstated": v["value"], "ci_low": v["ci_low"], "ci_high": v["ci_high"]}
        for tool in ("primary", "owlv2"):
            for st in ("correct", "misstated", "no_result_yet"):
                if tool == "primary" and st == "no_result_yet":
                    continue
                row[f"claims_{tool}_{st}"] = sum(1 for c in cl if c["tool"] == tool and c["status"] == st)
        row["interpret"] = row["n_images"] >= min_images
        rows.append(row)
    return rows
