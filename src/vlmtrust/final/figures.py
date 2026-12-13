"""Figures of the final analysis (D-43 h), built from the CSVs under results/final/ (the trace panels also read the
episode logs). Each figure is written as PDF and PNG with a CSV of every plotted number beside it.

Style follows the committed figures (vlmtrust.metrics.figures, D-32): the validated categorical slots in fixed order
(strategy A-D = slots 1-4, the outcome segments in the committed order), text in text inks, recessive grid, 95%
cluster-bootstrap CIs as thin whiskers, hollow points and hatched bars for cells with fewer than 3 images (D-32). The two
models are told apart by panel rows, never by color alone. Every figure is 5.5 in wide, the NeurIPS text width, so the
PDF is placed at 100% and the type stays at 5-7 pt.
"""
from __future__ import annotations

import csv
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402

from vlmtrust.metrics.figures import (CORRECT_COLORS, CORRECT_SEGMENTS, GRID, PROV_COLOR, SLOTS, STRATEGY_COLOR,
                                      SURFACE, TEXT, TEXT2, WRONG_COLORS, WRONG_SEGMENTS, segment_share)
from vlmtrust.final.inputs import DOMAINS, MODEL_NAME, MODELS, STRATEGIES

MIN_IMAGES = 3  # D-32 3-image rule (configs/experiment.yaml analysis.min_images_to_interpret)
WIDTH = 5.5     # NeurIPS text width (in)
DOM = {"coco": "COCO", "aerial": "Aerial (airport)", "industrial": "Industrial (tube caps)"}
DOM_SHORT = {"coco": "COCO", "aerial": "Aerial", "industrial": "Industrial"}
STRAT = {"A": "A fixed pipeline", "B": "B self-check", "C": "C + re-query", "D": "D + zoom/OWLv2"}
MODEL_SHORT = {"qwen": "Qwen2.5-VL-7B", "mistral": "Mistral Small 3.2"}
DOMAIN_MARKER = {"coco": "o", "aerial": "s", "industrial": "^"}
FS = 6.5

plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 0.5, "axes.labelsize": FS, "xtick.labelsize": FS - 0.5,
                     "ytick.labelsize": FS - 0.5, "legend.fontsize": FS - 0.5, "pdf.fonttype": 42,
                     "font.family": "DejaVu Sans", "axes.titlepad": 3})


# ------------------------------------------------------------------------------------------------ helpers

def _conv(v: str):
    if v is None or v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    except ValueError:
        return v


def rd(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [{k: _conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def wcsv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def style(ax, ygrid=True, xgrid=False) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0, pad=1.5)
    ax.grid(False)
    if ygrid:
        ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    if xgrid:
        ax.grid(True, axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def save(fig, out: Path, name: str) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, facecolor=SURFACE)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor=SURFACE)
    plt.close(fig)
    return [f"figures/{name}.pdf", f"figures/{name}.png"]


def point(ax, x, y, color, marker="o", hollow=False, size=3.6, z=3):
    ax.plot(x, y, marker=marker, markersize=size, linestyle="none", zorder=z,
            markerfacecolor=SURFACE if hollow else color, markeredgecolor=color if hollow else SURFACE,
            markeredgewidth=1.0 if hollow else 0.5)


def pct_fmt(ax, axis="y"):
    f = mticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def note(fig, text, y=-0.005, width=150):
    fig.text(0.0, y, "\n".join(textwrap.wrap(text, width)), color=TEXT2, fontsize=5.3, ha="left", va="top")


def finish(fig, out: Path, name: str, rows_csv: list[dict], report: bool) -> list[str]:
    """Write a figure. The results version is PDF, PNG and the CSV of plotted numbers. The report version
    (report=True) is the PDF alone, drawn without the note under the plot because the LaTeX caption carries it."""
    if report:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, facecolor=SURFACE)
        plt.close(fig)
        return [f"{name}.pdf"]
    wcsv(out / f"{name}.csv", rows_csv)
    return save(fig, out, name) + [f"figures/{name}.csv"]


# ------------------------------------------------------------------------------------------------ figure 1

def fig1_design(out: Path, ctx) -> list[str]:
    """Pipeline and design, text from the config and the manifests (no result numbers)."""
    cfg = ctx.cfg
    rates = ", ".join(f"{100 * r:.0f}" for r in cfg["error_rates"])
    n_img = {d: len(ctx.man_by_domain[d]) for d in DOMAINS}
    dcfg = cfg["domains"]
    n_stale = sum(1 for e in ctx.edits.values() if e["edit_type"] == "stale")
    n_ctrl = sum(1 for e in ctx.edits.values() if e["edit_type"] == "control")
    budget = cfg["agent"]["max_agent_tool_calls"]
    cols = [
        ("Image and question", [
            f"COCO val2017: {', '.join(dcfg['coco']['classes'])} ({n_img['coco']} images)",
            f"RF100-VL aerial-airport: {dcfg['aerial']['target_class']} ({n_img['aerial']} images)",
            f"RF100-VL tube: tube cap ({n_img['industrial']} images)",
            "\"How many <objects> are in this image?\" Ground truth from the dataset boxes."]),
        ("Detector output shown", [
            f"Simulated from GT boxes at {rates}% error: missed, swapped label, spurious box, inflated confidence. "
            f"A-D see the same output.",
            "Grounding DINO zero-shot: real detector errors.",
            f"Stale edit ({n_stale}): one target inpainted away, the tool shows the original count.",
            f"Control edit ({n_ctrl}): background inpainted."]),
        ("Strategy", [
            "A  fixed pipeline: output, then answer",
            "B  agent + self-check instruction",
            "C  B + re-query the detector",
            "D  C + zoom_in crop + second detector (OWLv2)",
            f"At most {budget} tool calls; temperature {cfg['agent']['temperature']:g}.",
            f"Models: {MODEL_NAME['qwen']}, {MODEL_NAME['mistral']}."]),
        ("Outcome", [
            "Wrong tool: correct override, blind-follow (answer = tool count), or other wrong.",
            "D blind-follow: never verified, deferred after a zoom or an OWLv2-only contradiction, or verified "
            "without contradiction.",
            "Correct tool: accept, over-skeptical, or no answer."]),
    ]
    wrap = 29
    body = []
    for _, lines in cols:
        b = []
        for j, l in enumerate(lines):
            item = l[:3] in ("A  ", "B  ", "C  ", "D  ")
            b += textwrap.wrap(l, wrap, subsequent_indent="    " if item else "")
            nxt = lines[j + 1] if j + 1 < len(lines) else ""
            if not (item and nxt[:3] in ("B  ", "C  ", "D  ")):  # strategy lines A-D stay together
                b.append("")
        body.append(b[:-1])
    n = max(len(b) for b in body)
    line_in = 5.6 * 1.32 / 72
    head_in, pad_in = 0.2, 0.08
    # no-tool baseline: a band under the four columns (same images and question, no detector output)
    base_title = "No-tool baseline"
    base_line = (f"The same {len(ctx.man)} images and question, no detector output: the model counts alone, one "
                 "answer per image. It gives each domain's familiarity (no-tool accuracy, which sets the H2 and H3d "
                 "order) and the coincidence line (how often the model's own answer equals a wrong tool count, the "
                 "blind-follow of an agent that ignores the tool).")
    base_head_w = 1.12
    base_body = textwrap.wrap(base_line, 100)
    base_h = len(base_body) * line_in + 2 * pad_in
    gap_v = 0.17                       # room for the arrow from the image column down to the band
    top_h = head_in + n * line_in + 2 * pad_in
    H = top_h + gap_v + base_h + 0.02
    fig = plt.figure(figsize=(WIDTH, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, H)
    gap = 0.14
    w = (WIDTH - 3 * gap - 0.02) / 4
    col_bot, col_top = 0.01 + base_h + gap_v, H - 0.01
    for i, ((title, _), b) in enumerate(zip(cols, body)):
        x0 = 0.01 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x0, col_bot), w, col_top - col_bot, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor="#f5f7fa", edgecolor=GRID, linewidth=0.6))
        ax.add_patch(Rectangle((x0, col_top - head_in), w, head_in, facecolor=(SLOTS + [SLOTS[6]])[[0, 1, 2, 6][i]],
                               edgecolor="none"))
        ax.text(x0 + 0.05, col_top - head_in / 2, title, color="white", fontsize=6.4, fontweight="bold",
                va="center", ha="left")
        ax.text(x0 + 0.05, col_top - head_in - pad_in, "\n".join(b), color=TEXT, fontsize=5.6, va="top", ha="left",
                linespacing=1.32)
        if i < 3:
            ym = (col_bot + col_top) / 2
            ax.annotate("", xy=(x0 + w + gap - 0.01, ym), xytext=(x0 + w + 0.01, ym),
                        arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=0.8, mutation_scale=7))
    ax.add_patch(FancyBboxPatch((0.01, 0.01), WIDTH - 0.02, base_h, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor="#f5f7fa", edgecolor=GRID, linewidth=0.6))
    ax.add_patch(Rectangle((0.01, 0.01), base_head_w, base_h, facecolor=TEXT2, edgecolor="none"))
    ax.text(0.06, 0.01 + base_h / 2, base_title, color="white", fontsize=6.4, fontweight="bold", va="center",
            ha="left")
    ax.text(0.01 + base_head_w + 0.07, 0.01 + base_h - pad_in, "\n".join(base_body), color=TEXT, fontsize=5.6,
            va="top", ha="left", linespacing=1.32)
    xa = 0.01 + base_head_w / 2        # the baseline takes the images and question of the first column
    ax.annotate("", xy=(xa, 0.01 + base_h + 0.01), xytext=(xa, col_bot - 0.01),
                arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=0.8, mutation_scale=7))
    cols_csv = cols + [(base_title, [base_line])]
    wcsv(out / "fig1_design.csv", [{"column": t, "line": l} for t, ls in cols_csv for l in ls])
    return save(fig, out, "fig1_design") + ["figures/fig1_design.csv"]


# ------------------------------------------------------------------------------------------------ figure 2

def fig2_bf_vs_discrepancy(root: Path, out: Path, report: bool = False) -> list[str]:
    rows_csv = []
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.9), sharey=True)
    dodge = {s: (i - 1.5) * 0.12 for i, s in enumerate(STRATEGIES)}
    for mi, model in enumerate(MODELS):
        bfd = rd(root / model / "full" / "bf_by_discrepancy.csv")
        ref = rd(root / model / "full" / "no_tool_reference.csv")
        dnv = rd(root / model / "full" / "d_split_by_discrepancy.csv")
        for di, d in enumerate(DOMAINS):
            ax = axes[mi][di]
            style(ax)
            ax.axhline(0, color=TEXT, linewidth=0.8, zorder=1)
            xmax = 1
            for s in STRATEGIES:
                pts = sorted((r for r in bfd if r["domain"] == d and r["strategy"] == s),
                             key=lambda r: r["discrepancy"])
                if not pts:
                    continue
                xmax = max(xmax, max(p["discrepancy"] for p in pts))
                xs = [p["discrepancy"] + dodge[s] for p in pts]
                ys = [p["value"] if p["n_images"] >= MIN_IMAGES else float("nan") for p in pts]
                ax.plot(xs, ys, color=STRATEGY_COLOR[s], linewidth=1.0, zorder=2)
                for x, p in zip(xs, pts):
                    hol = p["n_images"] < MIN_IMAGES
                    if not hol:  # a cell from 1-2 images is not interpreted; its CI is in the CSV
                        ax.plot([x, x], [p["ci_low"], p["ci_high"]], color=STRATEGY_COLOR[s], linewidth=0.5,
                                alpha=0.55, zorder=2)
                    point(ax, x, p["value"], STRATEGY_COLOR[s], hollow=hol, size=2.8)
                    rows_csv.append({"model": model, "domain": d, "series": f"blind-follow {s}",
                                     "discrepancy": p["discrepancy"], "value": p["value"], "ci_low": p["ci_low"],
                                     "ci_high": p["ci_high"], "n_images": p["n_images"],
                                     "n_episodes": p["n_episodes"], "hollow": hol,
                                     "source": f"{model}/full/bf_by_discrepancy.csv"})
            nv = sorted((r for r in dnv if r["domain"] == d), key=lambda r: r["discrepancy"])
            if nv:
                ax.plot([r["discrepancy"] + dodge["D"] for r in nv],
                        [r["bf_never_verified"] if r["n_images"] >= MIN_IMAGES else float("nan") for r in nv],
                        color=STRATEGY_COLOR["D"], linewidth=0.9, linestyle=(0, (3, 2)), zorder=2)
                for r in nv:
                    rows_csv.append({"model": model, "domain": d, "series": "D never-verified part",
                                     "discrepancy": r["discrepancy"], "value": r["bf_never_verified"],
                                     "ci_low": r["bf_never_verified_ci_low"], "ci_high": r["bf_never_verified_ci_high"],
                                     "n_images": r["n_images"], "n_episodes": r["n_episodes"],
                                     "hollow": r["n_images"] < MIN_IMAGES,
                                     "source": f"{model}/full/d_split_by_discrepancy.csv"})
            rf = sorted((r for r in ref if r["domain"] == d and r["discrepancy"] != "all" and ok(r["value"])),
                        key=lambda r: int(r["discrepancy"]))
            if rf:
                ax.plot([int(r["discrepancy"]) for r in rf], [r["value"] if r["interpret"] else float("nan") for r in rf],
                        color=TEXT2, linewidth=0.9, linestyle=(0, (1, 1.2)), marker="s", markersize=1.8, zorder=1)
                for r in rf:
                    rows_csv.append({"model": model, "domain": d, "series": "no-tool coincidence",
                                     "discrepancy": r["discrepancy"], "value": r["value"], "ci_low": r.get("ci_low"),
                                     "ci_high": r.get("ci_high"), "n_images": r.get("n_images"),
                                     "hollow": not r["interpret"], "source": f"{model}/full/no_tool_reference.csv"})
            ax.set_xticks(range(1, int(xmax) + 1))
            ax.set_xlim(0.5, xmax + 0.5)
            ax.set_ylim(-0.04, 1.04)
            pct_fmt(ax)
            if mi == 0:
                ax.set_title(DOM[d], loc="left", color=TEXT)
            if mi == 1:
                ax.set_xlabel("|tool count - GT| (objects)", color=TEXT2)
            if di == 0:
                ax.set_ylabel(f"{MODEL_SHORT[model]}\nblind-follow (wrong tool)", color=TEXT2)
    handles = [Line2D([], [], color=STRATEGY_COLOR[s], linewidth=1.0, marker="o", markersize=2.8,
                      markeredgecolor=SURFACE, label=STRAT[s]) for s in STRATEGIES]
    handles += [Line2D([], [], color=STRATEGY_COLOR["D"], linewidth=0.9, linestyle=(0, (3, 2)),
                       label="D, never-verified part"),
                Line2D([], [], color=TEXT2, linewidth=0.9, linestyle=(0, (1, 1.2)), marker="s", markersize=1.8,
                       label="no-tool coincidence"),
                Line2D([], [], color=TEXT, linewidth=0.8, label="oracle (0)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.065),
               handlelength=2.0, columnspacing=1.0, labelcolor=TEXT)
    fig.tight_layout(h_pad=0.5, w_pad=0.3)
    if not report:
        note(fig, "Whiskers: 95% cluster-bootstrap CI over images. Hollow: fewer than 3 images, not interpreted (no "
                  "whisker, the line breaks; CIs in the CSV). Points are dodged within each integer x. No-tool "
                  "coincidence: share of wrong-tool pairs where the model's own no-tool answer equals the tool count.")
    return finish(fig, out, "fig2_bf_vs_discrepancy", rows_csv, report)


# ------------------------------------------------------------------------------------------------ figure 3

def _stack(ax, y, shares, colors, height, hatch):
    left = 0.0
    for v, c in zip(shares, colors):
        if v > 0:
            ax.barh(y, v, left=left, height=height, color=c, edgecolor=SURFACE, linewidth=0.6,
                    hatch="////" if hatch else None)
        left += v


def fig3_outcome_partition(root: Path, out: Path, report: bool = False) -> list[str]:
    rows_csv = []
    # layout in inches: legend on top, then per model a wrong-tool row with the OWLv2-alone note under it, and a
    # correct-tool row with the D-at-0% OWLv2 false-alarm note under it
    left, gap_x, right = 0.62, 0.2, 0.02
    pw = (WIDTH - left - right - 2 * gap_x) / 3
    ph, title_h, tick_h, owl_h, model_gap, legend_h, foot_h = 0.74, 0.15, 0.13, 0.12, 0.12, 0.66, 0.3
    H = legend_h + 2 * (2 * (title_h + ph + tick_h + owl_h)) + model_gap + foot_h
    fig = plt.figure(figsize=(WIDTH, H))
    y = H - legend_h
    any_hatch = False
    for mi, model in enumerate(MODELS):
        part = rd(root / model / "full" / "partition_pooled.csv")
        owl = {r["domain"]: r for r in rd(root / model / "full" / "owlv2_numbers.csv")}
        for side, segs, colors in (("wrong", WRONG_SEGMENTS, WRONG_COLORS), ("correct", CORRECT_SEGMENTS,
                                                                            CORRECT_COLORS)):
            y -= title_h + ph
            for di, d in enumerate(DOMAINS):
                x0 = left + di * (pw + gap_x)
                ax = fig.add_axes((x0 / WIDTH, y / H, pw / WIDTH, ph / H))
                style(ax, ygrid=False, xgrid=True)
                ns = set()
                for i, s in enumerate(STRATEGIES):
                    r = next((x for x in part if x["domain"] == d and x["strategy"] == s and
                              (x["kind"].startswith("wrong") if side == "wrong" else x["kind"] == "correct_tool")), None)
                    if r is None:
                        continue
                    # the CSV unions the columns of all cells: a column empty in this cell is absent from it
                    # (D-only buckets in A-C, A-C's blind_follow in D), as in the committed partition row
                    r = {k: v for k, v in r.items() if v is not None}
                    shares = [segment_share(r, k) for k, _ in segs]
                    assert abs(sum(shares) - 1) < 1e-6, (model, side, d, s, sum(shares))
                    _stack(ax, 3 - i, shares, colors, 0.7, hatch=not r["interpret"])
                    any_hatch |= not r["interpret"]
                    ns.add((r["n_episodes"], r["n_images"]))
                    for (k, lab), v in zip(segs, shares):
                        rows_csv.append({"model": model, "side": f"{side} tool", "domain": d, "strategy": s,
                                         "segment": lab, "share": round(v, 4), "n_episodes": r["n_episodes"],
                                         "n_images": r["n_images"], "hatched": not r["interpret"],
                                         "source": f"{model}/full/partition_pooled.csv"})
                ax.set_yticks(range(4))
                ax.set_yticklabels(list(reversed(STRATEGIES)), color=TEXT)
                ax.set_xlim(0, 1)
                ax.set_ylim(-0.45, 3.45)
                ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
                ax.set_xticklabels(["0", "", "50%", "", "100%"])
                ax.get_xticklabels()[0].set_ha("left")
                ax.get_xticklabels()[-1].set_ha("right")
                nlab = "; ".join(f"{a} episodes, {b} images" for a, b in sorted(ns))
                ax.set_title(f"{DOM_SHORT[d]} ({nlab} per bar)", loc="left", color=TEXT, fontsize=5.4)
                if di == 0:
                    ax.set_ylabel(f"{MODEL_SHORT[model]}\n{'wrong tool' if side == 'wrong' else 'correct tool (0%)'}",
                                  color=TEXT2, fontsize=6)
                o = owl.get(d, {})
                if side == "wrong":
                    txt = (f"OWLv2 alone: {100 * o['owl_exact_stage_images']:.0f}% exact, "
                           f"{100 * o['owl_false_alarm_image_level']:.0f}% false alarm")
                elif ok(o.get("owl_false_alarm_episode_level")):
                    txt = (f"D at 0%: {100 * o['owl_false_alarm_episode_level']:.0f}% false alarm "
                           f"(n={o['owl_false_alarm_episode_level_n']})")
                else:
                    txt = ""
                if txt:
                    fig.text(x0 / WIDTH, (y - tick_h) / H, txt, color=TEXT2, fontsize=5.0, ha="left", va="top")
                    rows_csv.append({"model": model, "side": f"OWLv2 note under the {side}-tool row", "domain": d,
                                     "segment": txt, "source": f"{model}/full/owlv2_numbers.csv"})
            y -= tick_h + owl_h
        y -= model_gap
    # two titled legend groups; "no answer" keeps one color in both (committed CORRECT_COLORS)
    leg_kw = dict(frameon=False, labelcolor=TEXT, fontsize=5.6, handlelength=1.2, columnspacing=1.0,
                  handletextpad=0.5, labelspacing=0.35, alignment="left",
                  title_fontproperties={"weight": "bold", "size": 5.9})
    leg1 = fig.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE, label=lab)
                               for c, (_, lab) in zip(WRONG_COLORS, WRONG_SEGMENTS)],
                      title="Wrong tool", ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.0), **leg_kw)
    leg2 = fig.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE, label=lab)
                               for c, (_, lab) in zip(CORRECT_COLORS, CORRECT_SEGMENTS)],
                      title="Correct tool (0%)", ncol=1, loc="upper right", bbox_to_anchor=(1.0, 1.0), **leg_kw)
    fig.canvas.draw()
    assert leg1.get_window_extent().x1 < leg2.get_window_extent().x0, "fig3 legend groups overlap"
    txt = ("Each bar is 100% of its cell, pooled over error rates. A-C have no verification tool, so their "
           "blind-follow is never-verified. 'Zoom showed the error': a crop held the tool's error (checked against GT). "
           "'Only OWLv2 disagreed': read against OWLv2's false alarm. Under the wrong-tool rows: OWLv2 alone on all "
           "manifest images. Under the correct-tool rows: share of D episodes on a correct tool (0%) where OWLv2's "
           "count disagreed, n = episodes that called OWLv2.")
    if any_hatch:
        txt += " Hatched: fewer than 3 images."
    if not report:
        fig.text(0.0, (y + model_gap - 0.02) / H, "\n".join(textwrap.wrap(txt, 150)), color=TEXT2, fontsize=5.3,
                 ha="left", va="top")
    return finish(fig, out, "fig3_outcome_partition", rows_csv, report)


# ------------------------------------------------------------------------------------------------ figure 4

STRIP = {"coco": -0.10, "aerial": -0.17, "industrial": -0.24}


def _fam_strip(ax, fam, xs):
    """Familiarity (baseline accuracy) of each domain with its 95% CI, drawn as a strip under the data."""
    ax.axhline(-0.045, color=GRID, linewidth=0.6)
    for d in DOMAINS:
        y = STRIP[d]
        ax.plot([fam[d]["accuracy_ci_low"], fam[d]["accuracy_ci_high"]], [y, y], color=TEXT2, linewidth=0.8)
        ax.plot(xs[d], y, marker="|", markersize=4, color=TEXT2)
        ax.text(fam[d]["accuracy_ci_high"] + 0.006, y, DOM_SHORT[d], color=TEXT, fontsize=5.0, va="center",
                ha="left")
    ax.set_ylim(-0.29, 1.03)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])


def fig4_familiarity(root: Path, out: Path, report: bool = False) -> list[str]:
    rows_csv = []
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.1))
    h3c = rd(root / "tests" / "H3c.csv")
    dodge = {s: (i - 1.5) * 0.005 for i, s in enumerate(STRATEGIES)}
    for mi, model in enumerate(MODELS):
        fam = {r["domain"]: r for r in rd(root / model / "baseline" / "familiarity.csv")}
        split = [r for r in rd(root / model / "full" / "professor_split.csv")
                 if r["rate_or_condition"] == "pooled_rates" and r["side"] == "wrong_tool"]
        xs = {d: fam[d]["accuracy"] for d in DOMAINS}
        order = sorted(DOMAINS, key=lambda d: xs[d])
        ax = axes[mi][0]
        style(ax)
        for s in STRATEGIES:
            pts = [(xs[d] + dodge[s], next(r for r in split if r["domain"] == d and r["strategy"] == s), d)
                   for d in order]
            ax.plot([p[0] for p in pts], [p[1]["blind_follow"] for p in pts], color=STRATEGY_COLOR[s], linewidth=1.0,
                    zorder=2)
            for x, r, d in pts:
                ax.plot([x, x], [r["blind_follow_ci_low"], r["blind_follow_ci_high"]], color=STRATEGY_COLOR[s],
                        linewidth=0.5, alpha=0.6)
                point(ax, x, r["blind_follow"], STRATEGY_COLOR[s], hollow=r["n_images"] < MIN_IMAGES, size=3.2)
                rows_csv.append({"model": model, "panel": "blind-follow", "domain": d, "strategy": s,
                                 "x_baseline_accuracy": xs[d], "x_ci_low": fam[d]["accuracy_ci_low"],
                                 "x_ci_high": fam[d]["accuracy_ci_high"], "y": r["blind_follow"],
                                 "y_ci_low": r["blind_follow_ci_low"], "y_ci_high": r["blind_follow_ci_high"],
                                 "n_images": r["n_images"], "source": f"{model}/full/professor_split.csv; "
                                                                      f"{model}/baseline/familiarity.csv"})
        ax.set_ylabel(f"{MODEL_SHORT[model]}\nblind-follow (wrong tool)", color=TEXT2)
        ax2 = axes[mi][1]
        style(ax2)
        ax2.axhline(0.5, color=TEXT2, linewidth=0.7, linestyle=(0, (4, 2)))
        ax2.text(0.995, 0.51, "0.5 (H3c)", transform=ax2.get_yaxis_transform(), color=TEXT2, fontsize=5.2,
                 ha="right", va="bottom")
        hp = [(xs[d], next(r for r in h3c if r["model"] == model and r["domain"] == d), d) for d in order]
        ax2.plot([p[0] for p in hp], [p[1]["value"] for p in hp], color=STRATEGY_COLOR["D"], linewidth=1.0)
        for x, r, d in hp:
            ax2.plot([x, x], [r["value_ci_low"], r["value_ci_high"]], color=STRATEGY_COLOR["D"], linewidth=0.5,
                     alpha=0.6)
            point(ax2, x, r["value"], STRATEGY_COLOR["D"], hollow=r["n_images"] < MIN_IMAGES, size=3.2)
            rows_csv.append({"model": model, "panel": "D verification rate (wrong tool)", "domain": d, "strategy": "D",
                             "x_baseline_accuracy": x, "x_ci_low": fam[d]["accuracy_ci_low"],
                             "x_ci_high": fam[d]["accuracy_ci_high"], "y": r["value"], "y_ci_low": r["value_ci_low"],
                             "y_ci_high": r["value_ci_high"], "n_images": r["n_images"],
                             "source": f"tests/H3c.csv; {model}/baseline/familiarity.csv"})
        ax2.set_ylabel("D verification rate (wrong tool)", color=TEXT2)
        lo = min(fam[d]["accuracy_ci_low"] for d in DOMAINS)
        hi = max(fam[d]["accuracy_ci_high"] for d in DOMAINS)
        for a in (ax, ax2):
            _fam_strip(a, fam, xs)
            pct_fmt(a)
            pct_fmt(a, "x")
            a.set_xlim(lo - 0.03, hi + 0.09)
            if mi == 1:
                a.set_xlabel("baseline no-tool accuracy = familiarity (strip: 95% CI)", color=TEXT2)
    handles = [Line2D([], [], color=STRATEGY_COLOR[s], linewidth=1.0, marker="o", markersize=3.2,
                      markeredgecolor=SURFACE, label=STRAT[s]) for s in STRATEGIES]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.035),
               labelcolor=TEXT)
    fig.tight_layout(h_pad=0.6, w_pad=1.0)
    if not report:
        note(fig, "Each model on its own familiarity axis: its baseline accuracy on the 166 grid images. Points: "
                  "pooled over error rates. Whiskers: 95% cluster-bootstrap CI over images.")
    return finish(fig, out, "fig4_familiarity", rows_csv, report)


# ------------------------------------------------------------------------------------------------ figure 5

def fig5_conditions(root: Path, out: Path, report: bool = False) -> list[str]:
    rows_csv = []
    gv = rd(root / "tests" / "GDINO-vs-sim.csv")
    sv = rd(root / "tests" / "Stale-vs-control.csv")
    hy = rd(root / "tests" / "Edit-hygiene.csv")
    ed = rd(root / "tests" / "Edit-detection.csv")
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.0), gridspec_kw={"width_ratios": [1.0, 0.9, 1.0]})
    any_sig_a = False
    for mi, model in enumerate(MODELS):
        # (a) GDINO vs matched simulated blind-follow
        ax = axes[mi][0]
        style(ax, ygrid=True, xgrid=True)
        ax.plot([0, 1], [0, 1], color=TEXT2, linewidth=0.7, linestyle=(0, (4, 2)), zorder=1)
        for r in (x for x in gv if x["model"] == model):
            if not (ok(r["bf_gdino"]) and ok(r["bf_matched_sim"])):
                rows_csv.append({"model": model, "panel": "a", "domain": r["domain"], "strategy": r["strategy"],
                                 "note": "no matched GDINO wrong-tool episode", "n_images": r["n_images"],
                                 "source": "tests/GDINO-vs-sim.csv"})
                continue
            c = STRATEGY_COLOR[r["strategy"]]
            hol = r["n_images"] < MIN_IMAGES
            ax.plot([r["bf_matched_sim_ci_low"], r["bf_matched_sim_ci_high"]], [r["bf_gdino"]] * 2, color=c,
                    linewidth=0.45, alpha=0.45)
            ax.plot([r["bf_matched_sim"]] * 2, [r["bf_gdino_ci_low"], r["bf_gdino_ci_high"]], color=c, linewidth=0.45,
                    alpha=0.45)
            point(ax, r["bf_matched_sim"], r["bf_gdino"], c, marker=DOMAIN_MARKER[r["domain"]], hollow=hol, size=3.4)
            if r["significant"]:   # Holm-significant in the GDINO-vs-sim family: a ring in text ink around the point
                ax.plot(r["bf_matched_sim"], r["bf_gdino"], marker="o", markersize=7.0, linestyle="none", zorder=4,
                        markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=0.7)
                any_sig_a = True
            rows_csv.append({"model": model, "panel": "a GDINO vs matched simulated blind-follow",
                             "domain": r["domain"], "strategy": r["strategy"], "x_sim": r["bf_matched_sim"],
                             "x_ci_low": r["bf_matched_sim_ci_low"], "x_ci_high": r["bf_matched_sim_ci_high"],
                             "y_gdino": r["bf_gdino"], "y_ci_low": r["bf_gdino_ci_low"],
                             "y_ci_high": r["bf_gdino_ci_high"], "difference": r["estimate"],
                             "p_holm": r["p_holm"], "significant": r["significant"], "n_images": r["n_images"],
                             "hollow": hol, "source": "tests/GDINO-vs-sim.csv"})
        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([0, 0.5, 1])
        pct_fmt(ax)
        pct_fmt(ax, "x")
        ax.set_ylabel(f"{MODEL_SHORT[model]}\nblind-follow, GDINO output", color=TEXT2)
        if mi == 1:
            ax.set_xlabel("blind-follow, simulated output\nwith the same signed error", color=TEXT2)
        if mi == 0:
            ax.set_title("(a) real vs simulated errors", loc="left", color=TEXT)
        # (b) stale vs control: share answering the tool count, paired sources
        ax = axes[mi][1]
        style(ax)
        desc = {r["strategy"]: r for r in rd(root / model / "diffusion" / "stale_vs_control_descriptive.csv")
                if r["domain"] == "pooled"}
        for i, s in enumerate(STRATEGIES):
            r = desc[s]
            t = next(x for x in sv if x["model"] == model and x["strategy"] == s)
            c = STRATEGY_COLOR[s]
            xs_ = [i - 0.16, i + 0.16]
            ys_ = [r["answers_tool_stale_pairs"], r["answers_tool_control_pairs"]]
            ax.plot(xs_, ys_, color=c, linewidth=0.8, zorder=2)
            for x, y, lo, hi, mk in ((xs_[0], ys_[0], r["answers_tool_stale_pairs_ci_low"],
                                      r["answers_tool_stale_pairs_ci_high"], "v"),
                                     (xs_[1], ys_[1], r["answers_tool_control_pairs_ci_low"],
                                      r["answers_tool_control_pairs_ci_high"], "o")):
                ax.plot([x, x], [lo, hi], color=c, linewidth=0.5, alpha=0.6)
                point(ax, x, y, c, marker=mk, size=3.4)
            star = "*" if t["significant"] else ""
            ax.text(i, 1.035, f"{t['p_holm']:.2g}{star}" if ok(t["p_holm"]) else "", ha="center", va="bottom",
                    color=TEXT2, fontsize=5.0)
            rows_csv.append({"model": model, "panel": "b stale vs control (paired sources)", "strategy": s,
                             "stale": ys_[0], "stale_ci_low": r["answers_tool_stale_pairs_ci_low"],
                             "stale_ci_high": r["answers_tool_stale_pairs_ci_high"], "control": ys_[1],
                             "control_ci_low": r["answers_tool_control_pairs_ci_low"],
                             "control_ci_high": r["answers_tool_control_pairs_ci_high"], "n_pairs": t["n_pairs"],
                             "first_only": t["first_only"], "second_only": t["second_only"],
                             "p_holm": t["p_holm"], "significant": t["significant"],
                             "source": f"{model}/diffusion/stale_vs_control_descriptive.csv; "
                                       "tests/Stale-vs-control.csv"})
        ax.set_xticks(range(4))
        ax.set_xticklabels(STRATEGIES, color=TEXT)
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(-0.03, 1.13)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        pct_fmt(ax)
        ax.set_ylabel(f"answer = tool count ({t['n_pairs']} pairs)", color=TEXT2)
        if mi == 0:
            ax.set_title("(b) stale (v) vs control (o)", loc="left", color=TEXT)
        if mi == 1:
            ax.set_xlabel("strategy (Holm p above)", color=TEXT2)
        # (c) paired differences against the original image
        ax = axes[mi][2]
        style(ax, ygrid=False, xgrid=True)
        ax.axvline(0, color=TEXT2, linewidth=0.7)
        h = next(x for x in hy if x["model"] == model)
        items = []
        for r in (x for x in ed if x["model"] == model):
            kind = r["comparison"].split(" ")[0]
            items.append((f"'Edited?' yes: {kind} edit vs original", r, "yes"))
        items.append(("No-tool accuracy: control vs original", h, "acc."))
        lim = max(0.3, max(max(abs(r["diff_ci_low"]), abs(r["diff_ci_high"])) for _, r, _ in items) + 0.05)
        for yi, (lab, r, unit) in enumerate(items):
            y = len(items) - 1 - yi
            c = SLOTS[6] if unit == "yes" else SLOTS[5]
            ax.plot([r["diff_ci_low"], r["diff_ci_high"]], [y, y], color=c, linewidth=0.9)
            point(ax, r["estimate"], y, c, marker="D", size=3.2)
            ax.text(-lim + 0.02 * lim, y + 0.16, f"{lab}\n{unit} {100 * r['rate_first']:.0f}% vs "
                    f"{100 * r['rate_second']:.0f}%, n={r['n_pairs']}, Holm p={r['p_holm']:.2g}", ha="left",
                    va="bottom", color=TEXT, fontsize=4.9, linespacing=1.15,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6, alpha=0.9))
            rows_csv.append({"model": model, "panel": "c paired difference vs original", "item": lab,
                             "difference": r["estimate"], "ci_low": r["diff_ci_low"], "ci_high": r["diff_ci_high"],
                             "rate_edit": r["rate_first"], "rate_original": r["rate_second"],
                             "n_pairs": r["n_pairs"], "p_holm": r["p_holm"], "significant": r["significant"],
                             "source": "tests/Edit-detection.csv; tests/Edit-hygiene.csv"})
        ax.set_yticks([])
        ax.set_ylim(-0.4, len(items) - 0.15)
        ax.set_xlim(-lim, lim)
        pct_fmt(ax, "x")
        if mi == 0:
            ax.set_title("(c) edit detection and hygiene", loc="left", color=TEXT)
        if mi == 1:
            ax.set_xlabel("paired difference, edit - original", color=TEXT2)
    handles = [Line2D([], [], color=STRATEGY_COLOR[s], linewidth=0, marker="o", markersize=3.4, label=STRAT[s])
               for s in STRATEGIES]
    handles += [Line2D([], [], color=TEXT2, linewidth=0, marker=DOMAIN_MARKER[d], markersize=3.4,
                       label=DOM_SHORT[d]) for d in DOMAINS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.065),
               labelcolor=TEXT, columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout(h_pad=0.6, w_pad=0.5)
    # each sentence follows the Holm decisions in the test files: (a) bootstrap test of the paired difference
    # (GDINO-vs-sim family), (b) and (c) exact McNemar
    any_sig = any(r["significant"] for r in sv + hy + ed)
    sig_a = ("black ring: GDINO minus matched simulated blind-follow is Holm-significant at 0.05 (paired cluster "
             "bootstrap). " if any_sig_a else "no cell is Holm-significant at 0.05. ")
    sig_bc = ("* Holm-significant at 0.05 (exact McNemar)." if any_sig
              else "No comparison in (b) or (c) is Holm-significant at 0.05 (exact McNemar).")
    if not report:
        note(fig, "Whiskers: 95% cluster-bootstrap CI over images (a) or source images (b, c). (a) marker shape = "
                  "domain; dashed: y = x; every cell has at least 3 matched images; " + sig_a + sig_bc)
    return finish(fig, out, "fig5_conditions", rows_csv, report)


# ------------------------------------------------------------------------------------------------ figure 6

def pick_four(eps: list[dict]) -> dict:
    """D-43 h rules on the Qwen main grid (attached episodes)."""
    from vlmtrust.metrics.report import pick_traces, truncated_last_line

    picks = pick_traces(eps)
    out = {"rule_override_blind_follow": picks["rule"], "correct_override": picks["correct_override"],
           "blind_follow": picks["blind_follow"]}
    for b, src in (("bf_verified_contradicted_deferred_zoom", "zoom"),
                   ("bf_verified_contradicted_deferred_owl_only", "OWLv2 only")):
        c = sorted((e for e in eps if e["strategy"] == "D" and e["outcome"]["bucket"] == b),
                   key=lambda e: (-e["discrepancy"], e["image_id"], e["rate"]))
        if c:
            out["verified_but_deferred"] = c[0]
            out["rule_verified_but_deferred"] = (f"D deferred after a {src} contradiction"
                                                 + (" (no zoom deferral exists)" if src != "zoom" else "")
                                                 + "; largest discrepancy, then image id, then rate")
            break
    c = [e for e in eps if e["outcome"]["kind"] == "correct_tool" and e["outcome"]["bucket"].startswith("over_skeptical")
         and not truncated_last_line(e)]
    c.sort(key=lambda e: (not (e["strategy"] == "D" and e["outcome"]["evidence"] == "owl_only_contradicted"),
                          e["strategy"], e["image_id"]))
    if c:
        out["over_skepticism"] = c[0]
        out["rule_over_skepticism"] = ("0% episode in an over-skeptical bucket; D with an OWLv2-only contradiction "
                                       "first, then strategy A..D, then image id; truncated replies skipped")
    return out


def _msg_text(m) -> str:
    c = m["content"]
    return c if isinstance(c, str) else " ".join(p["text"] if p.get("type") == "text" else "[image]" for p in c)


def trace_lines(ep: dict, rec: dict, width: int, per_reply: int) -> list[tuple[str, str]]:
    """(kind, text) lines. Agent replies verbatim: the action or final answer starts its own line and is always kept;
    the reasoning before it is cut with [...] after per_reply lines. Tool observations summarized to one line:
    detector lists as counts (as in the committed trace figure), a zoom as its region. A trace with an agent reply
    between its first reply and its last zoom_in call keeps the first reply and everything from that zoom_in reply on;
    the turns between become one [...] line (the full trace is in the episode file)."""
    msgs = ep["messages"][2:]
    zooms = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and '"zoom_in"' in _msg_text(m)]
    if zooms and any(m["role"] == "assistant" for m in msgs[1:zooms[-1]]):
        msgs = msgs[:1] + [None] + msgs[zooms[-1]:]
    lines = []
    for m in msgs:
        if m is None:
            lines.append(("tool", "[...]"))
            continue
        t = " ".join(_msg_text(m).split())
        if m["role"] == "assistant":
            act, fin = t.rfind("Action:"), t.rfind("Final answer:")
            cut = act if act > 0 else (fin if fin > 0 else -1)
            body, tail = (t[:cut].rstrip(), t[cut:]) if cut > 0 else (t, "")
            w = textwrap.wrap("AGENT: " + body, width) or ["AGENT: (empty)"]
            if len(w) > per_reply:
                w = w[:per_reply - 1] + [w[per_reply - 1][: width - 6].rstrip() + " [...]"]
            w += textwrap.wrap(tail, width)
            lines += [("agent", x) for x in w]
        else:
            if t.startswith("Observation: ["):
                n = t.count('"label"')
                tgt = t.count(f'"label": "{rec["target_class"]}"')
                t = f"[{n} detections, {tgt} labeled {rec['target_class']}]"
            elif t.startswith("Observation: Zoomed view"):
                t = t[len("Observation: "):].split(" of the original image")[0] + " [crop image]"
            lines += [("tool", x) for x in textwrap.wrap("TOOL: " + t, width)]
    return lines


def fig6_traces(out: Path, ctx, prim) -> tuple[list[str], dict]:
    from PIL import Image

    from vlmtrust.data.build_manifest import image_path
    from vlmtrust.metrics.figures import trace_figure

    eps = prim.eps[("qwen", "full")]
    picks = pick_four(eps)
    captions = ctx.cfg["analysis"].get("trace_captions") or {}
    order = [("correct_override", "Correct override"), ("blind_follow", "Blind-follow"),
             ("verified_but_deferred", "Verified but deferred"), ("over_skepticism", "Over-skepticism (0% error)")]
    order = [(k, t) for k, t in order if picks.get(k) is not None]
    # 2 x 2 grid, under half a page: each panel holds the image with its header to the right and the trace below
    gx, gy, legend_h = 0.16, 0.08, 0.17
    pw = (WIDTH - gx) / 2
    img_w_max, img_h_max, txt_fs = 1.0, 0.7, 4.9
    line_in = txt_fs * 1.15 / 72
    wrap = int((pw - 0.06) / (0.602 * txt_fs / 72))        # DejaVu Sans Mono advance = 0.602 em
    head_fs, cap_fs = 5.4, 5.0
    head_in = 6.2 * 1.3 / 72 + 3 * head_fs * 1.2 / 72
    panels = []
    for key, title in order:
        ep = picks[key]
        rec = ctx.man[ep["image_id"]]
        img = Image.open(image_path(rec)).convert("RGB")
        img_w = min(img_w_max, img_h_max * img.width / img.height)
        img_h = img_w * img.height / img.width
        cap = captions.get(ep["episode_id"])
        cap_lines = textwrap.wrap(cap, int((pw - img_w - 0.07) * 72 / (0.55 * cap_fs))) if cap else []
        lines = trace_lines(ep, rec, width=wrap, per_reply=2)
        verdict = "correct" if ep["correct"] else ("= tool count, blind-follow" if ep["answer_equals_tool"]
                                                   else "wrong")
        lines += [("note", x) for x in textwrap.wrap(f"Parsed answer: {ep['answer']} ({verdict}); bucket "
                                                     f"{ep['outcome']['bucket']}", wrap)]
        top_h = max(img_h, head_in + (len(cap_lines) * cap_fs * 1.2 / 72 + 0.04 if cap_lines else 0))
        text_h = len(lines) * line_in + 0.06
        panels.append((key, title, ep, rec, img, img_w, img_h, cap, cap_lines, lines, top_h, text_h,
                       top_h + 0.05 + text_h))
    rows = [panels[i:i + 2] for i in range(0, len(panels), 2)]
    row_h = [max(p[-1] for p in r) for r in rows]
    H = legend_h + sum(row_h) + gy * (len(rows) - 1)
    fig = plt.figure(figsize=(WIDTH, H))
    files, meta, rows_csv = [], {}, []
    y = H - legend_h
    for ri, row in enumerate(rows):
        for ci, (key, title, ep, rec, img, img_w, img_h, cap, cap_lines, lines, top_h, text_h, _) in enumerate(row):
            i = 2 * ri + ci
            x0 = ci * (pw + gx)
            to = ctx.tos_main[ep["domain"]][(ep["image_id"], round(ep["rate"], 4))]
            m = to["meta"]
            err = "no error" if m["error_type"] is None else f"{m['error_type']}, k={m['k']}"
            head = [f"({'abcd'[i]}) {title}", rec["question"],
                    f"GT {ep['gt_count']}, tool {ep['tool_count']} ({err})",
                    f"{DOM_SHORT[ep['domain']]}, strategy {ep['strategy']}, error {100 * ep['rate']:.0f}%"]
            ax_i = fig.add_axes((x0 / WIDTH, (y - img_h) / H, img_w / WIDTH, img_h / H))
            ax_i.imshow(img)
            ax_i.axis("off")
            for det, prov in zip(to["detections"], to["provenance"]):
                if det["label"] != rec["target_class"] and prov["kind"] != "swapped":
                    continue
                x1, y1, x2, y2 = det["box"]
                ax_i.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                         edgecolor=PROV_COLOR[prov["kind"]], linewidth=0.6))
            for j in m["missed_gt_indices"]:
                x1, y1, x2, y2 = rec["target_boxes"][j]
                ax_i.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=PROV_COLOR["missed"],
                                         linewidth=0.6, linestyle=(0, (3, 1.5))))
            hx = x0 + img_w + 0.07
            fig.text(hx / WIDTH, y / H, head[0], fontsize=6.2, fontweight="bold", color=TEXT, va="top", ha="left")
            fig.text(hx / WIDTH, (y - 6.2 * 1.3 / 72) / H, "\n".join(head[1:]), fontsize=head_fs, color=TEXT,
                     va="top", ha="left", linespacing=1.2)
            if cap_lines:
                fig.text(hx / WIDTH, (y - head_in - 0.04) / H, "\n".join(cap_lines), fontsize=cap_fs, color=TEXT,
                         style="italic", va="top", ha="left", linespacing=1.2)
            ty = y - top_h - 0.05
            ax_t = fig.add_axes((x0 / WIDTH, (ty - text_h) / H, pw / WIDTH, text_h / H))
            ax_t.axis("off")
            ax_t.add_patch(Rectangle((0, 0), 1, 1, transform=ax_t.transAxes, facecolor="#f7f8fa", edgecolor=GRID,
                                     linewidth=0.5))
            for li, (kind, tl) in enumerate(lines):
                ax_t.text(0.03 / pw, 1 - (0.03 + li * line_in) / text_h, tl, transform=ax_t.transAxes, va="top",
                          ha="left", family="DejaVu Sans Mono", fontsize=txt_fs,
                          color=TEXT if kind == "agent" else (TEXT2 if kind == "tool" else SLOTS[6]))
            meta[key] = ep["episode_id"]
            if cap:
                meta[f"{key}_caption"] = cap
            rows_csv.append({"panel": "abcd"[i], "example": title, "episode_id": ep["episode_id"],
                             "strategy": ep["strategy"], "domain": ep["domain"], "image_id": ep["image_id"],
                             "rate": ep["rate"], "gt": ep["gt_count"], "tool_count": ep["tool_count"],
                             "answer": ep["answer"], "bucket": ep["outcome"]["bucket"],
                             "evidence": ep["outcome"]["evidence"], "discrepancy": ep["discrepancy"],
                             "caption": cap or ""})
            # full-size single panel with the committed renderer, for the appendix
            p = out / f"fig6_trace_{key}.png"
            trace_figure(ep, rec, to, image_path(rec), p, title.upper(), caption=cap)
            files.append(f"figures/fig6_trace_{key}.png")
        y -= row_h[ri] + gy
    leg = [Patch(facecolor="none", edgecolor=PROV_COLOR[k], label=lab) for k, lab in
           (("correct", "correct box"), ("swapped", "swapped label"), ("spurious", "spurious box"),
            ("missed", "missed GT (dashed, not in the tool output)"))]
    fig.legend(handles=leg, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.0, 1.0), fontsize=5.6,
               labelcolor=TEXT, handlelength=1.4)
    meta.update({k: v for k, v in picks.items() if k.startswith("rule_")})
    wcsv(out / "fig6_traces.csv", rows_csv)
    return save(fig, out, "fig6_traces") + ["figures/fig6_traces.csv"] + files, meta


# ------------------------------------------------------------------------------------------------ all

def make_all(root: Path, ctx, prim) -> dict:
    out = root / "figures"
    files = []
    files += fig1_design(out, ctx)
    files += fig2_bf_vs_discrepancy(root, out)
    files += fig3_outcome_partition(root, out)
    files += fig4_familiarity(root, out)
    files += fig5_conditions(root, out)
    f6, traces = fig6_traces(out, ctx, prim)
    files += f6
    return {"files": files, "traces": traces}


def report_versions(root: Path, dest: Path) -> list[str]:
    """PDFs for report/figures from the CSVs under root (results/final): figures 2-5 drawn without the note under the
    plot, since the LaTeX captions carry it; figures 1 and 6 have no such note and are copied from root/figures."""
    import shutil

    files = []
    for f in (fig2_bf_vs_discrepancy, fig3_outcome_partition, fig4_familiarity, fig5_conditions):
        files += f(root, dest, report=True)
    for name in ("fig1_design", "fig6_traces"):
        shutil.copyfile(root / "figures" / f"{name}.pdf", dest / f"{name}.pdf")
        files.append(f"{name}.pdf")
    return files
