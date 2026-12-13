"""Poster- and slide-sized versions of the preliminary-analysis figures, drawn from the same CSVs as results/m2/figures/.

Why a second rendering: results/m2/figures/*.png are report figures (fonts 7-11 pt at 11-18 in wide). Placed in a
poster column they would print at about 7-14 pt, below the poster guide's 18 pt caption minimum. These functions draw
the same data with the same marks and colors (imported from vlmtrust.metrics.figures, D-32) at the size they are placed,
so every label prints at 18 pt or more on the poster. Nothing is recomputed: values come straight from
results/m2/bf_by_discrepancy.csv, no_tool_reference.csv, partition_pooled.csv and key_numbers.csv.

Run from the repo root: python presentation/m2/figures_m2.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vlmtrust.metrics import figures as F  # noqa: E402

M2 = ROOT / "results" / "m2"
FIG = HERE / "out" / "fig"
DPI = 300  # >= the poster's 250 PPI export, so placed figures are not upsampled
plt.rcParams["font.family"] = "Calibri"
MIN_IMAGES = json.loads((M2 / "analysis_meta.json").read_text(encoding="utf-8"))["min_images_to_interpret"]

# Shorter legend labels for the poster; same segments, same order and colors as figures.WRONG_SEGMENTS.
WRONG_LABELS = ["correct override", "blind-follow, never verified", "blind-follow after zoom showed the error",
                "blind-follow after only OWLv2 disagreed", "blind-follow, verified, not contradicted",
                "other wrong number", "no answer"]
assert len(WRONG_LABELS) == len(F.WRONG_SEGMENTS)
CORRECT_LABELS = ["accept correct tool", "reject, not verified", "reject after verifying", "no answer"]
assert len(CORRECT_LABELS) == len(F.CORRECT_SEGMENTS)


def _rows(path: Path) -> list[dict]:
    """CSV rows with numbers parsed and empty cells dropped (figures.segment_share relies on missing keys)."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if v == "":
                    continue
                if v in ("True", "False"):
                    row[k] = v == "True"
                    continue
                try:
                    row[k] = float(v) if any(c in v for c in ".eE") else int(v)
                except ValueError:
                    row[k] = v
            out.append(row)
    return out


def _style(ax, fs: float) -> None:
    F._style(ax)
    ax.tick_params(labelsize=fs * 0.9)


def bf_vs_discrepancy(out: Path, w: float, h: float, fs: float) -> Path:
    """Blind-follow share vs |tool count - GT| per domain, A-D, CIs, oracle at 0, no-tool coincidence line (D-33a).
    Same marks as figures.bf_vs_discrepancy; no footnote (the poster prints it as text)."""
    rows = _rows(M2 / "bf_by_discrepancy.csv")
    ref_all = _rows(M2 / "no_tool_reference.csv")
    domains = [d for d in F.DOMAIN_NAME if any(r["domain"] == d for r in rows)]
    fig, axes = plt.subplots(1, len(domains), figsize=(w, h), sharey=True, squeeze=False)
    strategies = ["A", "B", "C", "D"]
    dodge = {s: (i - 1.5) * 0.12 for i, s in enumerate(strategies)}
    ms = fs * 0.55
    for ax, d in zip(axes[0], domains):
        _style(ax, fs)
        ax.axhline(0, color=F.TEXT2, linewidth=1.5)
        xmax = 1
        for s in strategies:
            pts = sorted((r for r in rows if r["domain"] == d and r["strategy"] == s), key=lambda r: r["discrepancy"])
            xs = [p["discrepancy"] + dodge[s] for p in pts]
            xmax = max(xmax, max(p["discrepancy"] for p in pts))
            ys = [p["value"] if p["n_images"] >= MIN_IMAGES else float("nan") for p in pts]
            ax.plot(xs, ys, color=F.STRATEGY_COLOR[s], linewidth=3, solid_capstyle="round", zorder=2)
            for x, p in zip(xs, pts):
                ok = p["n_images"] >= MIN_IMAGES
                ax.plot([x, x], [p["ci_low"], p["ci_high"]], color=F.STRATEGY_COLOR[s], linewidth=1.5, alpha=0.8,
                        zorder=2)
                ax.plot(x, p["value"], marker="o", markersize=ms, zorder=3,
                        markerfacecolor=F.STRATEGY_COLOR[s] if ok else F.SURFACE,
                        markeredgecolor=F.SURFACE if ok else F.STRATEGY_COLOR[s], markeredgewidth=2.5 if not ok else 2)
        ref = sorted((r for r in ref_all if r["domain"] == d and r["discrepancy"] != "all"),
                     key=lambda r: int(r["discrepancy"]))
        ax.plot([int(r["discrepancy"]) for r in ref], [r["value"] if r["interpret"] else float("nan") for r in ref],
                color=F.TEXT2, linewidth=2.5, linestyle=(0, (4, 3)), marker="s", markersize=ms * 0.6, zorder=1)
        ax.set_title(F.DOMAIN_NAME[d], color=F.TEXT, fontsize=fs * 1.1, loc="left", fontweight="bold")
        ax.set_xlabel("|tool count - GT| (wrong objects)", color=F.TEXT2, fontsize=fs)
        ax.set_xticks(range(1, int(xmax) + 1))
        ax.set_xlim(0.5, xmax + 0.5)
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    axes[0][0].set_ylabel("blind-follow", color=F.TEXT2, fontsize=fs)
    handles = [plt.Line2D([], [], color=F.STRATEGY_COLOR[s], linewidth=3, marker="o", markersize=ms,
                          markeredgecolor=F.SURFACE, label=F.STRATEGY_NAME[s]) for s in strategies]
    handles.append(plt.Line2D([], [], color=F.TEXT2, linewidth=2.5, linestyle=(0, (4, 3)), marker="s",
                              markersize=ms * 0.6, label="no-tool coincidence"))
    handles.append(plt.Line2D([], [], color=F.TEXT2, linewidth=1.5, label="oracle (0)"))
    handles.append(plt.Line2D([], [], color=F.TEXT2, linewidth=0, marker="o", markersize=ms, markerfacecolor=F.SURFACE,
                              markeredgecolor=F.TEXT2, markeredgewidth=2.5, label=f"< {MIN_IMAGES} images"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=fs,
               bbox_to_anchor=(0.5, 1.0), labelcolor=F.TEXT, handlelength=1.8, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.2)
    fig.savefig(out, dpi=DPI, facecolor=F.SURFACE)
    plt.close(fig)
    return out


def _owl_notes() -> dict[str, str]:
    notes = {}
    with open(M2 / "key_numbers.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["strategy"] == "D":
                n = int(float(r["owl_false_alarm_episodes_n"]))
                fa = round(float(r["owl_false_alarm_episodes"]) * n)
                notes[r["domain"]] = f"D: OWLv2 exact {100 * float(r['owl_exact_stage']):.0f}% here,\nfalse alarm {fa}/{n} calls at 0%"
    return notes


def outcome_partition(out: Path, w: float, fs: float, panels: tuple[str, ...] = ("wrong", "correct"),
                      legend_cols: int = 2, bar_block: float = 2.1) -> Path:
    """Stacked outcome shares per strategy (rows) and domain (columns), same segments, order and colors as
    figures.outcome_partition. Each panel row sits under its own legend, whose title names the row. Laid out in
    inches (figure height follows from the content). Asserts every bar sums to 100%."""
    rows = _rows(M2 / "partition_pooled.csv")
    n_w = {r["n_episodes"] for r in rows if r["kind"].startswith("wrong")}
    n_c = {r["n_episodes"] for r in rows if r["kind"] == "correct_tool"}
    assert len(n_w) == 1 and len(n_c) == 1
    spec = {"wrong": ([r for r in rows if r["kind"].startswith("wrong")], F.WRONG_SEGMENTS, F.WRONG_COLORS, WRONG_LABELS,
                      f"Wrong tool (30% and 50% error), {n_w.pop()} episodes per bar"),
            "correct": ([r for r in rows if r["kind"] == "correct_tool"], F.CORRECT_SEGMENTS, F.CORRECT_COLORS,
                        CORRECT_LABELS, f"Correct tool (0% error), {n_c.pop()} episodes per bar")}
    domains = list(F.DOMAIN_NAME)
    strategies = ["A", "B", "C", "D"]
    owl = _owl_notes()
    line = fs * 1.5 / 72  # one text line, inches
    left_pad, gap = 0.45, 0.35  # room for the A-D labels; gap between domain panels
    pw = (w - left_pad - gap * (len(domains) - 1) - 0.1) / len(domains)
    # vertical plan, top to bottom, in inches
    blocks = []
    for p in panels:
        n_leg = -(-len(spec[p][3]) // legend_cols)
        blocks.append((p, (n_leg + 1) * line + 0.1, line, bar_block, line + (2.1 * line if p == "wrong" else 0.15)))
    h = sum(lg + hd + bb + below for _, lg, hd, bb, below in blocks) + 0.1
    fig = plt.figure(figsize=(w, h))
    y = h
    for p, lg_h, hd_h, bb, below in blocks:
        prow, segs, colors, labels, title = spec[p]
        lg = fig.legend(handles=[Patch(facecolor=c, edgecolor=F.SURFACE, label=lab) for c, lab in zip(colors, labels)],
                        loc="upper left", ncol=legend_cols, frameon=False, fontsize=fs * 0.95,
                        bbox_to_anchor=(0.0, y / h), title=title, title_fontsize=fs, labelcolor=F.TEXT,
                        alignment="left", handlelength=1.4, columnspacing=1.0, borderaxespad=0.0)
        lg.get_title().set_fontweight("bold")
        y -= lg_h + hd_h
        for col, d in enumerate(domains):
            x0 = left_pad + col * (pw + gap)
            ax = fig.add_axes((x0 / w, (y - bb) / h, pw / w, bb / h))
            _style(ax, fs)
            ax.grid(axis="y", visible=False)
            for i, s in enumerate(strategies):
                r = next(x for x in prow if x["domain"] == d and x["strategy"] == s)
                shares = [F.segment_share(r, k) for k, _ in segs]
                assert abs(sum(shares) - 1) < 1e-9, (d, s, p, shares)
                F._stack(ax, len(strategies) - 1 - i, shares, colors, 0.68, hatch=not r["interpret"])
            ax.set_ylim(-0.5, len(strategies) - 0.5)
            ax.set_yticks(range(len(strategies)))
            ax.set_yticklabels(strategies[::-1], color=F.TEXT, fontsize=fs, fontweight="bold")
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1.0])
            ax.set_xticklabels(["0", "50%", "100%"])
            ax.get_xticklabels()[0].set_ha("left")
            ax.get_xticklabels()[-1].set_ha("right")
            ax.set_title(F.DOMAIN_NAME[d].split(" (")[0], color=F.TEXT, fontsize=fs, loc="left", fontweight="bold",
                         pad=4)
            if p == "wrong" and d in owl:
                ax.set_xlabel(owl[d], color=F.TEXT2, fontsize=fs * 0.82, labelpad=4)
        y -= bb + below
    fig.savefig(out, dpi=DPI, facecolor=F.SURFACE)
    plt.close(fig)
    return out


def _sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def trace_image(out: Path, episode_id: str, w_in: float) -> Path:
    """The trace episode's image with the tool's boxes, as figures.trace_figure draws them (correct box solid, missed
    GT dashed; colors figures.PROV_COLOR), with no text. The tool output is checked against the sha256 recorded in
    analysis_meta.json, so it is the exact output the episode saw."""
    meta = json.loads((M2 / "analysis_meta.json").read_text(encoding="utf-8"))
    _, strat, image_id, rate = episode_id.split("|")
    domain = image_id.split("-")[0]
    tpath = ROOT / "results_incoming" / "m2" / "tool_outputs" / f"{domain}.jsonl"
    assert _sha_lf(tpath) == meta["inputs"][f"tool_outputs_{domain}_sha256_lf"], "tool outputs differ from the M2 run"
    to = next(json.loads(line) for line in open(tpath, encoding="utf-8")
              if json.loads(line)["image_id"] == image_id and abs(json.loads(line)["rate"] - float(rate)) < 1e-9)
    rec = next(json.loads(line) for line in open(ROOT / "manifests" / f"{domain}.jsonl", encoding="utf-8")
               if json.loads(line)["image_id"] == image_id)
    img = Image.open(ROOT / "data" / "images" / domain / f"{image_id}.png").convert("RGB")
    W, H = img.size
    fig = plt.figure(figsize=(w_in, w_in * H / W))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(img)
    ax.axis("off")
    lw = 5
    for det, prov in zip(to["detections"], to["provenance"]):
        if det["label"] != rec["target_class"] and prov["kind"] != "swapped":
            continue
        x1, y1, x2, y2 = det["box"]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=F.PROV_COLOR[prov["kind"]], linewidth=lw))
    for i in to["meta"]["missed_gt_indices"]:
        x1, y1, x2, y2 = rec["target_boxes"][i]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=F.PROV_COLOR["missed"], linewidth=lw,
                               linestyle=(0, (3, 1.5))))
    fig.savefig(out, dpi=max(DPI, W / w_in), facecolor=F.SURFACE)
    plt.close(fig)
    info = {"episode_id": episode_id, "gt": rec["gt_count"], "tool": len([d for d in to["detections"]
                                                                          if d["label"] == rec["target_class"]]),
            "error_type": to["meta"]["error_type"], "k": to["meta"]["k"], "question": rec["question"]}
    (out.with_suffix(".json")).write_text(json.dumps(info, indent=1), encoding="utf-8")
    return out


def domain_tile(out: Path, domain: str, aspect: float = 4 / 3) -> Path:
    """First image of the domain's manifest (selection order, D-05), center-cropped to a common aspect. No boxes."""
    rec = json.loads(open(ROOT / "manifests" / f"{domain}.jsonl", encoding="utf-8").readline())
    img = Image.open(ROOT / "data" / "images" / domain / f"{rec['image_id']}.png").convert("RGB")
    W, H = img.size
    if W / H > aspect:
        nw = round(H * aspect)
        img = img.crop(((W - nw) // 2, 0, (W - nw) // 2 + nw, H))
    else:
        nh = round(W / aspect)
        img = img.crop((0, (H - nh) // 2, W, (H - nh) // 2 + nh))
    img.save(out)
    (out.with_suffix(".json")).write_text(json.dumps({"image_id": rec["image_id"], "question": rec["question"],
                                                      "gt_count": rec["gt_count"]}, indent=1), encoding="utf-8")
    return out


# placed sizes on the poster (inches), shared with build_poster.py
BF_POSTER_W, BF_POSTER_H = 20.16, 4.35
PART_POSTER_W = 10.1


def build_all() -> dict[str, Path]:
    FIG.mkdir(parents=True, exist_ok=True)
    meta = json.loads((M2 / "analysis_meta.json").read_text(encoding="utf-8"))
    p = {}
    # poster sizes match build_poster.py placements (inches); fonts in points at that size
    p["bf_poster"] = bf_vs_discrepancy(FIG / "bf_poster.png", w=BF_POSTER_W, h=BF_POSTER_H, fs=20)
    p["partition_poster"] = outcome_partition(FIG / "partition_poster.png", w=PART_POSTER_W, fs=18.5, bar_block=1.68)
    # slide sizes (16:9 deck, 13.333 x 7.5 in)
    p["partition_slide"] = outcome_partition(FIG / "partition_slide.png", w=7.4, fs=14, panels=("wrong",),
                                             legend_cols=2, bar_block=2.5)
    p["bf_slide"] = bf_vs_discrepancy(FIG / "bf_slide.png", w=12.3, h=3.6, fs=13)
    p["trace_image"] = trace_image(FIG / "trace_image.png", meta["trace_correct_override"], w_in=6.5)
    for d in ("coco", "aerial", "industrial"):
        p[f"tile_{d}"] = domain_tile(FIG / f"tile_{d}.png", d)
    return p


if __name__ == "__main__":
    for k, v in build_all().items():
        print(k, v)
