"""Static figures for the M2 poster and the report (matplotlib, PNG). Figure data always comes with a CSV table view.

Style (dataviz reference palette, validated with the skill's validate_palette.js, light mode: worst adjacent CVD dE
11.8, normal-vision dE 20.5; four slots are below 3:1 contrast on white, so every figure has a legend and a CSV table):
categorical slots in fixed order, 2 px lines, >= 8 px markers with a white ring, hairline solid grid, 2 px white gaps
between stacked segments, text in text inks only. Cells with fewer than `min_images` images are drawn hollow / hatched
and labeled "not interpreted" (user rule, Dec 5).
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
STRATEGY_COLOR = {s: SLOTS[i] for i, s in enumerate(("A", "B", "C", "D"))}
STRATEGY_NAME = {"A": "A fixed pipeline", "B": "B self-check agent", "C": "C + re-query", "D": "D + zoom/OWLv2"}
DOMAIN_NAME = {"coco": "COCO", "aerial": "Aerial (airport)", "industrial": "Industrial (tube caps)"}
WRONG_SEGMENTS = [("correct_override", "correct override"), ("bf_never_verified", "blind-follow, never verified"),
                  ("bf_verified_contradicted_deferred_zoom", "blind-follow after zoom showed the error (deferred)"),
                  ("bf_verified_contradicted_deferred_owl_only", "blind-follow after only OWLv2 disagreed (deferred)"),
                  ("bf_verified_uncontradicted", "blind-follow, verified, not contradicted"),
                  ("answered_other", "other wrong number"), ("no_answer", "no answer")]
CORRECT_SEGMENTS = [("accept", "accept correct tool"), ("over_skeptical_unverified", "over-skeptical, not verified"),
                    ("over_skeptical_verified", "over-skeptical, verified"), ("no_answer", "no answer")]
# slots in fixed order (wrong-tool panel: 7 slots, validated: worst adjacent CVD dE 11.8, normal 20.5). "no answer" keeps
# the same slot in both panels so one entity has one color (correct-tool order validated: CVD 12.6, normal 28.1; D-32)
WRONG_COLORS = SLOTS[: len(WRONG_SEGMENTS)]
CORRECT_COLORS = SLOTS[:3] + [WRONG_COLORS[-1]]


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def bf_vs_discrepancy(rows: list[dict], out: Path, min_images: int, title_suffix: str = "",
                      reference: list[dict] | None = None) -> Path:
    """rows: domain, strategy, discrepancy, n_images, n_episodes, value, ci_low, ci_high (blind-follow share).
    reference: no_tool_reference rows (domain, discrepancy, value, interpret; D-33a): the share of wrong-tool pairs where
    the model's own no-tool answer equals the tool count, drawn as a gray dashed line that breaks at not-interpreted
    points (its CIs are in no_tool_reference.csv)."""
    domains = [d for d in DOMAIN_NAME if any(r["domain"] == d for r in rows)]
    fig, axes = plt.subplots(1, len(domains), figsize=(4.2 * len(domains), 3.6), sharey=True, squeeze=False)
    strategies = [s for s in ("A", "B", "C", "D") if any(r["strategy"] == s for r in rows)]
    dodge = {s: (i - (len(strategies) - 1) / 2) * 0.12 for i, s in enumerate(strategies)}
    any_hollow = False
    for ax, d in zip(axes[0], domains):
        _style(ax)
        ax.axhline(0, color=TEXT2, linewidth=1)
        xmax = 1
        for s in strategies:
            pts = sorted((r for r in rows if r["domain"] == d and r["strategy"] == s), key=lambda r: r["discrepancy"])
            if not pts:
                continue
            xs = [p["discrepancy"] + dodge[s] for p in pts]
            xmax = max(xmax, max(p["discrepancy"] for p in pts))
            # the line joins adjacent interpreted points only (a not-interpreted point breaks it), so a single-image
            # cell cannot dominate the trend or be bridged over
            ys = [p["value"] if p["n_images"] >= min_images else float("nan") for p in pts]
            ax.plot(xs, ys, color=STRATEGY_COLOR[s], linewidth=2, solid_capstyle="round", zorder=2)
            for x, p in zip(xs, pts):
                ok = p["n_images"] >= min_images
                any_hollow |= not ok
                ax.plot([x, x], [p["ci_low"], p["ci_high"]], color=STRATEGY_COLOR[s], linewidth=1, alpha=0.8, zorder=2)
                ax.plot(x, p["value"], marker="o", markersize=8, zorder=3,
                        markerfacecolor=STRATEGY_COLOR[s] if ok else SURFACE, markeredgecolor=STRATEGY_COLOR[s] if not ok
                        else SURFACE, markeredgewidth=2 if not ok else 1.5)
        ref = sorted((r for r in reference or [] if r["domain"] == d and r["discrepancy"] != "all"
                      and r["value"] is not None), key=lambda r: int(r["discrepancy"]))
        if ref:
            ax.plot([int(r["discrepancy"]) for r in ref], [r["value"] if r["interpret"] else float("nan") for r in ref],
                    color=TEXT2, linewidth=1.5, linestyle=(0, (4, 3)), marker="s", markersize=4, zorder=1)
            xmax = max(xmax, max(int(r["discrepancy"]) for r in ref))
        ax.set_title(DOMAIN_NAME[d], color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("|tool count - GT| (objects)", color=TEXT2, fontsize=9)
        ax.set_xticks(range(1, int(xmax) + 1))
        ax.set_xlim(0.5, xmax + 0.5)
        ax.set_ylim(-0.04, 1.04)
        ax.text(0.55, 0.02, "oracle", color=TEXT2, fontsize=8, va="bottom", ha="left")
    axes[0][0].set_ylabel("blind-follow share\n(wrong-tool episodes)", color=TEXT2, fontsize=9)
    handles = [plt.Line2D([], [], color=STRATEGY_COLOR[s], linewidth=2, marker="o", markersize=7,
                          markeredgecolor=SURFACE, label=STRATEGY_NAME[s]) for s in strategies]
    if reference:
        handles.append(plt.Line2D([], [], color=TEXT2, linewidth=1.5, linestyle=(0, (4, 3)), marker="s", markersize=4,
                                  label="no-tool coincidence: own answer = tool count"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02), labelcolor=TEXT)
    note = "Bars: 95% cluster-bootstrap CI over images. Oracle = never follows a wrong tool (0)."
    if reference:
        note += (" Dashed gray: share of wrong-tool image-rate pairs where the model's own no-tool answer already equals"
                 " the tool count (blind-follow of an agent that ignores the tool).")
    if any_hollow:
        note += f" Hollow points: fewer than {min_images} images, not interpreted (the line breaks there)."
    fig.text(0.01, -0.02, note + title_suffix, color=TEXT2, fontsize=8, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def _stack(ax, y, shares: list[float], colors: list[str], height: float, hatch: bool) -> None:
    left = 0.0
    for v, c in zip(shares, colors):
        if v > 0:
            ax.barh(y, v, left=left, height=height, color=c, edgecolor=SURFACE, linewidth=2,
                    hatch="//" if hatch else None)
        left += v


def outcome_partition(rows_wrong: list[dict], rows_correct: list[dict], out: Path, min_images: int,
                      owl_note: dict[str, str] | None = None) -> Path:
    """Stacked shares per strategy (rows) and domain (columns). Top: wrong-tool episodes (pooled rates); bottom:
    correct-tool (0%) episodes. rows_*: partition rows (pooled). owl_note: domain -> short text printed with D's
    wrong-tool bar: OWLv2 standalone exact accuracy on the images of this stage and its episode-level false alarm with
    its count (D-29 flagged-domain rule, D-30)."""
    domains = [d for d in DOMAIN_NAME if any(r["domain"] == d for r in rows_wrong + rows_correct)]
    strategies = ["A", "B", "C", "D"]
    panels = [(rows, segs, colors, title) for rows, segs, colors, title in
              ((rows_wrong, WRONG_SEGMENTS, WRONG_COLORS, "wrong tool (nonzero rates)"),
               (rows_correct, CORRECT_SEGMENTS, CORRECT_COLORS, "correct tool (0%)")) if rows]
    fig, axes = plt.subplots(len(panels), len(domains), figsize=(4.4 * len(domains), 2.8 * len(panels)),
                             squeeze=False)
    for col, d in enumerate(domains):
        for row_i, (rows, segs, colors, title) in enumerate(panels):
            ax = axes[row_i][col]
            _style(ax)
            ax.grid(axis="y", visible=False)
            labels = []
            for i, s in enumerate(strategies):
                r = next((x for x in rows if x["domain"] == d and x["strategy"] == s), None)
                y = len(strategies) - 1 - i
                if r is None:
                    labels.append((y, s, ""))
                    continue
                shares = [segment_share(r, key) for key, _ in segs]
                _stack(ax, y, shares, colors, 0.62, hatch=not r["interpret"])
                tag = f"n_img={r['n_images']}, n_ep={r['n_episodes']}"
                if not r["interpret"]:
                    tag += ", not interpreted"
                labels.append((y, s, tag))
            if row_i == 0 and (owl_note or {}).get(d):  # under the wrong-tool panel, where D's deferral segments are
                ax.set_xlabel(f"D: {owl_note[d]}", color=TEXT2, fontsize=7.5)
            ax.set_yticks([y for y, _, _ in labels])
            ax.set_yticklabels([s for _, s, _ in labels], color=TEXT, fontsize=10)
            for y, _, tag in labels:
                ax.text(1.0, y + 0.42, tag, ha="right", va="center", color=TEXT2, fontsize=7)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
            ax.set_title(f"{DOMAIN_NAME[d]}: {title}", color=TEXT, fontsize=10, loc="left")
    leg1 = [Patch(facecolor=c, edgecolor=SURFACE, label=lab) for c, (_, lab) in zip(WRONG_COLORS, WRONG_SEGMENTS)]
    leg2 = [Patch(facecolor=c, edgecolor=SURFACE, label=lab) for c, (_, lab) in zip(CORRECT_COLORS, CORRECT_SEGMENTS)]
    fig.legend(handles=leg1, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06),
               title="wrong-tool episodes", title_fontsize=8, labelcolor=TEXT)
    if rows_correct:
        fig.legend(handles=leg2, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06),
                   title="correct-tool episodes", title_fontsize=8, labelcolor=TEXT)
    fig.text(0.01, -0.1, f"Each bar sums to 100% of its cell. A-C have no verification tool, so their blind-follow is "
                         f"never-verified. Hatched: fewer than {min_images} images, not interpreted.\n"
                         f"D: 'zoom showed the error' = a crop contained the tool's error (missed, spurious or swapped "
                         f"object; checked against GT); 'only OWLv2 disagreed' = OWLv2's count differed and no crop showed "
                         f"an error, so read it against OWLv2's false-alarm rate.",
             color=TEXT2, fontsize=8, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


def segment_share(row: dict, key: str) -> float:
    """Share of a figure segment in a partition row. A-C blind_follow is drawn as never-verified; other_wrong is split
    into a wrong number vs no answer."""
    n = row["n_episodes"]
    if key == "bf_never_verified" and "blind_follow" in row:
        return row["blind_follow"] / n
    if key == "answered_other":
        return row.get("sub_answered_other", 0) / n
    if key == "no_answer" and row["kind"].startswith("wrong"):
        return sum(row.get(f"sub_{x}", 0) for x in ("no_parseable_answer", "bound_or_range", "empty_reply",
                                                    "context_overflow")) / n
    return row.get(key, 0) / n


PROV_COLOR = {"correct": SLOTS[5], "swapped": SLOTS[1], "spurious": SLOTS[7], "other": "#9c9c9c", "missed": SLOTS[3]}


def trace_figure(ep: dict, rec: dict, tool_out: dict, image_path: Path, out: Path, heading: str,
                 caption: str | None = None) -> Path:
    """Image with the tool's boxes (by provenance; missed GT dashed) and the agent trace beside it. caption: text
    printed under the image panel (analysis.trace_captions, D-34)."""
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    fig = plt.figure(figsize=(11, 5.2))
    ax_i = fig.add_axes((0.01, 0.06, 0.46, 0.84))
    ax_t = fig.add_axes((0.49, 0.02, 0.5, 0.9))
    ax_i.imshow(img)
    ax_i.axis("off")
    lw = 2
    for det, prov in zip(tool_out["detections"], tool_out["provenance"]):
        if det["label"] != rec["target_class"] and prov["kind"] not in ("swapped",):
            continue  # draw the target-class boxes and the swapped ones; other classes would clutter the panel
        x1, y1, x2, y2 = det["box"]
        ax_i.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=PROV_COLOR[prov["kind"]], linewidth=lw))
    for i in tool_out["meta"]["missed_gt_indices"]:
        x1, y1, x2, y2 = rec["target_boxes"][i]
        ax_i.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=PROV_COLOR["missed"], linewidth=lw,
                                 linestyle=(0, (4, 2))))
    m = tool_out["meta"]
    ax_i.set_title(f"{rec['question']}  GT = {ep['gt_count']}, tool = {ep['tool_count']} "
                   f"({m['error_type']}, k = {m['k']})", color=TEXT, fontsize=9, loc="left")
    leg = [Patch(facecolor="none", edgecolor=PROV_COLOR[k], label=lab) for k, lab in
           (("correct", "correct box"), ("swapped", "swapped label"), ("spurious", "spurious box"),
            ("missed", "missed GT (not in tool output)"))]
    ax_i.legend(handles=leg, loc="lower left", bbox_to_anchor=(0, -0.1), ncol=4, frameon=False, fontsize=7,
                labelcolor=TEXT)
    if caption:
        ax_i.text(0, -0.13, "\n".join(textwrap.wrap(caption, 95)), transform=ax_i.transAxes, va="top", ha="left",
                  fontsize=8, color=TEXT, style="italic")
    ax_t.axis("off")
    lines = [f"{heading}", f"strategy {ep['strategy']} | {ep['domain']} | {ep['image_id']} | error {ep['rate']:.0%}", ""]
    msgs = ep["messages"][2:]  # skip system + first user message (shown as the image and title)
    for msg in msgs:
        if msg["role"] == "assistant":
            lines += textwrap.wrap("AGENT: " + " ".join(msg["content"].split()), 92) or ["AGENT: (empty)"]
        else:
            text = msg["content"] if isinstance(msg["content"], str) else " ".join(
                p["text"] if p["type"] == "text" else "[image]" for p in msg["content"])
            text = " ".join(text.split())
            if text.startswith("Observation: ["):
                n = text.count('"label"')
                tgt = text.count(f'"label": "{rec["target_class"]}"')
                text = f"Observation: [{n} detections, {tgt} labeled {rec['target_class']}]"
            lines += textwrap.wrap("TOOL: " + text, 92)
        lines.append("")
    verdict = "correct" if ep["correct"] else ("= tool count (blind-follow)" if ep["answer_equals_tool"] else "wrong")
    lines.append(f"Parsed answer: {ep['answer']}  ({verdict})")
    max_lines = 46  # what fits the panel at 7 pt; the full trace is in the episode log
    if len(lines) > max_lines:
        lines = lines[: max_lines - 2] + ["...", f"(first lines only; full trace: {ep['episode_id']})"]
    ax_t.text(0, 1, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7.2, color=TEXT)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out
