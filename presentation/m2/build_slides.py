"""Video slides: 6 slides, 16:9 (13.333 x 7.5 in), editable .pptx (python-pptx).

Style (course video guidelines): white background, the poster's purple only in the header bar and accents, Calibri only,
titles 32-40 pt, body 20-24 pt, at most 3-4 short lines per slide, slide numbers bottom right, no gradients, shadows,
animations, emojis or clip art. Figures are the poster's figures (figures_m2.py) at slide size. Numbers come from
m2_numbers.load(); each slide's speaker notes hold that slide's part of video_script.md.

Run from the repo root: python presentation/m2/build_slides.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_m2 as FM  # noqa: E402
import m2_numbers  # noqa: E402
from build_poster import BAR, DARK, LIGHT, PALE, PURPLE, TINT, template_assets, trace_quotes  # noqa: E402
from pptx_kit import P, Run, add_line, add_rect, add_text, block_height, n_lines, shape_text, text_width_in  # noqa: E402

ROOT = HERE.parents[1]
OUT = HERE / "out"
SW, SH = 13.333, 7.5
M = 0.6  # side margin
TITLE_PT, BODY_PT, SMALL_PT, CAP_PT = 34, 22, 20, 18
GRAY, WHITE = "5B4F60", "FFFFFF"
HEADSHOT = ROOT / "docs" / "course" / "headshot.jpg"
WPM = 148


def script_sections() -> dict[int, dict]:
    text = (HERE / "video_script.md").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"<!-- slide (\d+) \| ([\d:]+)-([\d:]+) -->\n## [^\n]*\n\n(.*?)(?=\n<!-- slide|\n## Word counts|\Z)",
                         text, re.S):
        k = int(m.group(1))
        body = " ".join(m.group(4).split())
        t0, t1 = (int(x.split(":")[0]) * 60 + int(x.split(":")[1]) for x in (m.group(2), m.group(3)))
        out[k] = {"text": body, "words": len(body.split()), "start": m.group(2), "end": m.group(3), "seconds": t1 - t0}
    return out


def headshot_circle() -> Path | None:
    if not HEADSHOT.exists():
        return None
    im = Image.open(HEADSHOT).convert("RGB")
    im = im.crop((175, 20, 1045, 890)).resize((900, 900), Image.LANCZOS)  # square around the face
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).ellipse((0, 0, im.size[0] - 1, im.size[1] - 1), fill=255)
    out = Image.new("RGBA", im.size, (255, 255, 255, 0))
    out.paste(im, (0, 0), mask)
    p = OUT / "assets" / "headshot_circle.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    out.save(p)
    return p


def new_slide(prs, title: str | None, number: int, notes: str):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    from pptx_kit import rgb
    s.background.fill.fore_color.rgb = rgb(WHITE)
    if title:
        bar = add_rect(s, 0, 0, SW, 1.05, BAR, name="header bar")
        add_text(s, M, 0.0, SW - 2 * M, 1.05, [P([Run(title, b=True)], size=TITLE_PT, color=WHITE)], anchor="m",
                 name="title")
        assert text_width_in(title, TITLE_PT, bold=True) < SW - 2 * M, f"title wraps: {title}"
    add_text(s, SW - 1.2, SH - 0.5, 0.75, 0.35, [P(str(number), size=14, color=GRAY, align="r")], name="slide number")
    s.notes_slide.notes_text_frame.text = notes
    return s


def build() -> Path:
    N = m2_numbers.load()
    figs = FM.build_all()
    assets = template_assets()
    sc = script_sections()
    assert sorted(sc) == [1, 2, 3, 4, 5, 6], sorted(sc)
    trace = json.loads((FM.FIG / "trace_image.json").read_text(encoding="utf-8"))
    tq = trace_quotes()  # asserts A answered with the tool's count; same image and rate as the drawn D episode
    assert trace["episode_id"].split("|")[2] == tq["image_id"] and (trace["gt"], trace["tool"]) == (tq["gt"], tq["tool"])
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)

    # 1 ---------------------------------------------------------------- title, team, name, headshot
    s = new_slide(prs, None, 1, sc[1]["text"])
    add_rect(s, 0, 0, SW, 2.55, BAR, name="title band")
    add_text(s, M, 0.35, SW - 2 * M, 1.9,
             [P([Run("Do Vision-Language Agents Know When to Distrust Their Tools?", b=True)], size=40, color=WHITE)],
             anchor="m", name="title")
    add_text(s, M, 3.0, 7.6, 3.0, [
        P([Run("Team #41", b=True)], size=30, color=PURPLE, space_after=4),
        P([Run("Khushal Trivedi", b=True)], size=30, color=DARK, space_after=14),
        P("Khoury College of Computer Sciences, Northeastern University", size=SMALL_PT, color=DARK, space_after=4),
        P("Supervised by: Prof. Ryan Rad", size=SMALL_PT, color=DARK, space_after=4),
        P("CS6180 Generative AI, M2 progress presentation", size=SMALL_PT, color=GRAY)], name="team and name")
    s.shapes.add_picture(str(assets["logo"]), Inches(M), Inches(6.3), width=Inches(2.9))
    hs = headshot_circle()
    d = 3.7
    if hs:
        s.shapes.add_picture(str(hs), Inches(SW - M - d - 0.3), Inches(2.95), width=Inches(d), height=Inches(d))
    else:  # placeholder if the headshot file is missing
        ph = add_rect(s, SW - M - d - 0.3, 2.95, d, d, TINT, shape=MSO_SHAPE.OVAL, line=PALE, name="headshot placeholder")
        shape_text(ph, [P("headshot", size=SMALL_PT, color=GRAY, align="c")])

    # 2 ---------------------------------------------------------------- why it matters
    s = new_slide(prs, "Why it matters: a wrong tool becomes a wrong answer", 2, sc[2]["text"])
    iw, y0 = 7.2, 1.6
    im = Image.open(figs["trace_image"])
    ih = iw * im.size[1] / im.size[0]
    s.shapes.add_picture(str(figs["trace_image"]), Inches(M), Inches(y0), width=Inches(iw))
    from vlmtrust.metrics import figures as F
    lx = M
    for txt, col in (("tool box", F.PROV_COLOR["correct"]), ("missed by the tool", F.PROV_COLOR["missed"])):
        add_rect(s, lx, y0 + ih + 0.12, 0.24, 0.24, None, line=col.lstrip("#"), line_w=3, name=f"legend {txt}")
        add_text(s, lx + 0.32, y0 + ih + 0.06, 2.6, 0.35, [P(txt, size=16, color=DARK)], name=f"legend t {txt}")
        lx += text_width_in(txt, 16) + 0.75
    rx, rw = M + iw + 0.45, SW - M - (M + iw + 0.45)
    why = [
        P([Run("The tool found "), Run(f"{trace['tool']} of {trace['gt']}", b=True, color=PURPLE),
           Run(" tube caps.")], size=BODY_PT, color=DARK, space_after=10),
        P([Run("The fixed pipeline answered "), Run(str(tq["a_answer"]), b=True, color=PURPLE), Run(".")],
          size=BODY_PT, color=DARK, space_after=10),
        P("Inspection and robotics agents run with no one checking each answer.", size=BODY_PT, color=DARK)]
    add_text(s, rx, y0, rw, block_height(why, rw), why, name="why text")
    q = [P([Run("Question: ", b=True, color=PURPLE),
            Run("does the agent notice, check and override a wrong tool, and does that change when its own vision is "
                "weaker?", b=True)], size=SMALL_PT, color=DARK)]
    qh = block_height(q, rw - 0.4) + 0.4
    assert y0 + block_height(why, rw) + 0.15 < y0 + ih - qh
    add_text(s, rx, y0 + ih - qh, rw, qh, q, fill=TINT, margin=0.2, name="question box")

    # 3 ---------------------------------------------------------------- design + pipeline (the poster's pipeline, left to right)
    s = new_slide(prs, "Design: same wrong tool, four strategies, every step logged", 3, sc[3]["text"])
    pipeline_horizontal(s, N, F)
    add_text(s, M, 5.05, SW - 2 * M, 1.9, [
        P([Run("3 domains: ", b=True), Run("COCO, airports from the air, industrial tube caps")], size=BODY_PT,
          color=DARK, bullet="•", bullet_color=LIGHT, indent=0.32, space_after=8),
        P([Run("Model: ", b=True), Run(f"Qwen2.5-VL-7B, 4-bit AWQ, free Colab {N['gpu'].split()[-1]}, temperature 0")],
          size=BODY_PT, color=DARK, bullet="•", bullet_color=LIGHT, indent=0.32, space_after=8),
        P([Run("Paired: ", b=True), Run("every strategy sees the same corrupted output for an image and rate")],
          size=BODY_PT, color=DARK, bullet="•", bullet_color=LIGHT, indent=0.32)], name="design text")

    # 4 ---------------------------------------------------------------- progress
    s = new_slide(prs, "Progress: the full pipeline runs end to end", 4, sc[4]["text"])
    stats = [(f"{N['n_episodes']}", "M2 grid episodes"), (f"{N['n_errors']}", "errors"),
             (f"{N['n_checks_ok']}/{N['n_checks']}", "integrity checks pass"),
             (f"{N['wall_min']} min", f"for the grid on a {N['gpu'].split()[-1]}")]
    cw, gap = (SW - 2 * M - 3 * 0.3) / 4, 0.3
    for k, (big, lab) in enumerate(stats):
        x = M + k * (cw + gap)
        add_rect(s, x, 1.4, cw, 1.6, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=f"stat card {k}")
        add_text(s, x, 1.47, cw, 0.85, [P([Run(big, b=True)], size=44, color=PURPLE, align="c")], anchor="m",
                 name=f"stat {k}")
        assert n_lines(P(lab, size=SMALL_PT), cw - 0.2) == 1, lab
        add_text(s, x + 0.1, 2.32, cw - 0.2, 0.6, [P(lab, size=SMALL_PT, color=DARK, align="c")], name=f"stat label {k}")
    tw, tg, ty = 2.45, 0.22, 3.6
    th = tw * 3 / 4
    names = [("coco", "COCO"), ("aerial", "Aerial"), ("industrial", "Industrial")]
    for k, (dkey, name) in enumerate(names):
        x = M + k * (tw + tg)
        s.shapes.add_picture(str(figs[f"tile_{dkey}"]), Inches(x), Inches(ty), width=Inches(tw), height=Inches(th))
        add_text(s, x, ty + th + 0.04, tw, 0.45,
                 [P([Run(f"{name}  ", b=True), Run(N[f"fam_{dkey}"], b=True, color=PURPLE)], size=SMALL_PT, color=DARK,
                    align="c")], name=f"tile label {dkey}")
    add_text(s, M, ty + th + 0.5, 3 * tw + 2 * tg, 0.4,
             [P(f"No-tool counting accuracy (pilot, {N['n_pilot']} images each) sets the familiarity axis",
                size=16, color=GRAY, align="c")], name="tiles caption")
    rx = M + 3 * tw + 2 * tg + 0.45
    add_text(s, rx, ty + 0.05, SW - M - rx, 3.0, [
        P("Built: corruption engine, agent with 4 strategies, metrics and stats", size=SMALL_PT, color=DARK,
          bullet="✓", bullet_color="00A35A", indent=0.32, space_after=10),
        P(f"OWLv2 tuned on held-out images: aerial exact {N['owl_aer_before']} → {N['owl_aer_after']}",
          size=SMALL_PT, color=DARK, bullet="✓", bullet_color="00A35A", indent=0.32, space_after=10),
        P(f"Config frozen, so the final grid reuses all {N['n_episodes']} episodes", size=SMALL_PT, color=DARK,
          bullet="✓", bullet_color="00A35A", indent=0.32)], name="built text")

    # 5 ---------------------------------------------------------------- preliminary results
    s = new_slide(prs, f"Preliminary: agents copy wrong tools {N['bf_range']} of the time", 5, sc[5]["text"])
    pim = Image.open(figs["partition_slide"])
    pw = 7.3
    ph = pw * pim.size[1] / pim.size[0]
    s.shapes.add_picture(str(figs["partition_slide"]), Inches(M - 0.1), Inches(1.3), width=Inches(pw))
    rx = M + pw + 0.25
    rw = SW - M - rx
    calls = [(f"{N['aer_zoom_def']} of {N['aer_zoom_ev']}", "aerial: zoom showed the error, agent kept the tool's count"),
             (f"{N['coco_os_A']} → {N['coco_os_B']} of {N['n_correct_cell']}",
              "COCO: self-check prompt doubles rejections of a correct tool"),
             (N["os_range_industrial"], "industrial: correct tool rejected"),
             (N["mis_pct"], "of D episodes misquote a tool count (exploratory)")]
    blocks = [[P([Run(big, b=True)], size=28, color=PURPLE, space_after=0), P(lab, size=SMALL_PT, color=DARK)]
              for big, lab in calls]
    hs_ = [block_height(b, rw) for b in blocks]
    cgap = (ph - 0.1 - sum(hs_)) / (len(blocks) - 1)
    assert cgap >= 0.1, cgap
    y = 1.35
    for (big, _), paras, h in zip(calls, blocks, hs_):
        add_text(s, rx, y, rw, h, paras, name=f"callout {big}")
        y += h + cgap
    add_text(s, M, SH - 0.62, SW - 2 * M - 1.0, 0.4,
             [P([Run(f"Preliminary: n={N['n_img']} images/domain; Holm-corrected tests not yet significant.", b=True)],
                size=CAP_PT, color=GRAY)], name="prelim note")
    assert y - cgap < SH - 0.65, y
    assert 1.3 + ph < SH - 0.65, ph

    # 6 ---------------------------------------------------------------- plan for the final 8 days
    s = new_slide(prs, "Plan for the final 8 days (Dec 7-14)", 6, sc[6]["text"])
    plan = [("Mon Dec 7", f"Full grid: {N['full_new']:,} new episodes, M2 reused"),
            ("Tue Dec 8", "Real Grounding DINO tool condition"),
            ("Dec 9-10", "Diffusion edits, controls, edit test"),
            ("Dec 10-11", "Second model family through an API"),
            ("Dec 12-14", "Stats, error analysis, NeurIPS report")]
    bw, bg = (SW - 2 * M - 4 * 0.25) / 5, 0.25
    add_line(s, M, 2.15, SW - M, 2.15, PALE, 3)
    for k, (date, task) in enumerate(plan):
        x = M + k * (bw + bg)
        dot = add_rect(s, x + bw / 2 - 0.13, 2.02, 0.26, 0.26, PURPLE, shape=MSO_SHAPE.OVAL, name=f"dot {k}")
        add_text(s, x, 1.45, bw, 0.45, [P([Run(date, b=True)], size=SMALL_PT, color=PURPLE, align="c")],
                 name=f"date {k}")
        assert n_lines(P(task, size=SMALL_PT), bw - 0.2) <= 3, task
        card = add_rect(s, x, 2.5, bw, 1.45, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, name=f"task {k}")
        shape_text(card, [P(task, size=SMALL_PT, color=DARK, align="c")], margin=0.1)
    add_text(s, M, 4.45, SW - 2 * M, 2.5, [
        P([Run("Expected challenges", b=True)], size=BODY_PT + 2, color=PURPLE, space_after=6),
        P([Run("Free-GPU sessions drop: ", b=True), Run("every run resumes from its JSONL log")], size=BODY_PT,
          color=DARK, bullet="•", bullet_color=LIGHT, indent=0.32, space_after=6),
        P([Run("Verifier reliability per domain: ", b=True),
           Run(f"OWLv2 exact {N['owl_exact_m2_aerial']} aerial, {N['owl_exact_m2_coco']} COCO, "
               f"{N['owl_exact_m2_industrial']} industrial")], size=BODY_PT, color=DARK, bullet="•",
          bullet_color=LIGHT, indent=0.32, space_after=6),
        P([Run("Small n per domain: ", b=True),
           Run(f"{N['n_img']} images now, {N['man_coco']} in the final grid ({N['man_aerial']} aerial)")], size=BODY_PT,
          color=DARK, bullet="•", bullet_color=LIGHT, indent=0.32)], name="challenges")

    out = OUT / "slides_m2.pptx"
    prs.save(out)
    stats = {k: {kk: v[kk] for kk in ("start", "end", "seconds", "words")} | {"seconds_at_wpm": round(v["words"] / WPM * 60)}
             for k, v in sc.items()}
    stats["total"] = {"words": sum(v["words"] for v in sc.values()), "seconds": sum(v["seconds"] for v in sc.values()),
                      "seconds_at_wpm": round(sum(v["words"] for v in sc.values()) / WPM * 60)}
    (OUT / "script_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return out


def pipeline_horizontal(s, N, F) -> None:
    """The poster's pipeline (same steps, colors and labels), laid out left to right."""
    steps = [("1  Question", [P("“How many tube caps are in this image?”", size=CAP_PT, color=DARK)]),
             ("2  Detector", [P(f"{N['rates'].replace('/', ' / ')}% of objects wrong:", size=CAP_PT, color=DARK),
                              P("missed, swapped, spurious", size=CAP_PT, color=DARK)]),
             ("3  Strategy", [P([Run("A ", b=True), Run("read tool, answer")], size=CAP_PT, color=DARK),
                              P([Run("B ", b=True), Run("+ self-check")], size=CAP_PT, color=DARK),
                              P([Run("C ", b=True), Run("+ re-query")], size=CAP_PT, color=DARK),
                              P([Run("D ", b=True), Run("+ zoom, OWLv2")], size=CAP_PT, color=DARK)]),
             ("4  Logged trace", [P("every message, tool call and return (JSONL)", size=CAP_PT, color=DARK)]),
             ("5  Outcome", None)]
    gap = 0.32
    bw = (SW - 2 * M - 4 * gap) / 5
    y, h = 1.45, 3.3
    for k, (title, body) in enumerate(steps):
        x = M + k * (bw + gap)
        add_rect(s, x, y, bw, h, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, line=PALE, line_w=1.25,
                 name=f"step {k + 1}")
        add_text(s, x + 0.15, y + 0.12, bw - 0.3, 0.45, [P([Run(title, b=True)], size=SMALL_PT, color=DARK)],
                 name=f"step title {k + 1}")
        if body:
            add_text(s, x + 0.15, y + 0.62, bw - 0.3, h - 0.75, body, name=f"step body {k + 1}")
        if k < 4:
            add_rect(s, x + bw + 0.04, y + h / 2 - 0.2, gap - 0.08, 0.4, LIGHT, shape=MSO_SHAPE.RIGHT_ARROW,
                     name=f"arrow {k + 1}")
    x = M + 4 * (bw + gap)
    outs = [("correct override", F.SLOTS[0]), ("blind-follow, never verified", F.SLOTS[1]),
            ("blind-follow, verified but deferred", F.SLOTS[2]), ("other wrong number", F.SLOTS[5])]
    yy = y + 0.62
    for txt, col in outs:
        add_rect(s, x + 0.15, yy + 0.06, 0.22, 0.22, col.lstrip("#"), name=f"outcome sq {txt}")
        para = [P(txt, size=16, color=DARK)]
        hh = block_height(para, bw - 0.6)
        add_text(s, x + 0.45, yy, bw - 0.55, hh, para, name=f"outcome {txt}")
        yy += hh + 0.08
    assert yy < y + h - 0.05, (yy, y + h)


if __name__ == "__main__":
    print(build())
    print((OUT / "script_stats.json").read_text(encoding="utf-8"))
