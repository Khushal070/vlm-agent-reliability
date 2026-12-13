"""Poster, 40 x 27 in landscape, as an editable .pptx (python-pptx).

Look: Capstone_Template_3-1.pptx (lavender page #ECE6EE, purple section bars #755882, text #423149, Northeastern
logos taken from the template). Font sizes follow the course poster guide: title 80 pt, section headings 48 pt,
body 26 pt, captions 20 pt. Every number comes from m2_numbers.load() (files in results/), and the trace quotes are
read from the main-grid subset episode log.

Run from the repo root: python presentation/m2/build_poster.py   (then export.py for the PNG)
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import segno
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures_m2 as FM  # noqa: E402
import m2_numbers  # noqa: E402
from pptx_kit import P, Run, Stack, add_line, add_rect, add_text, block_height, rgb, shape_text, text_width_in  # noqa: E402

ROOT = HERE.parents[1]
OUT = HERE / "out"
ASSETS = OUT / "assets"
TEMPLATE = ROOT / "docs" / "course" / "Capstone_Template_3-1.pptx"
REPO_URL = "https://github.com/Khushal070/vlm-agent-reliability"

# template palette
DARK, PURPLE, BAR, LIGHT, PALE, BG = "423149", "654C70", "755882", "9274A0", "A48BAF", "ECE6EE"
TINT = "F4F0F6"  # lighter tint of the template lavender, for boxes inside white panels
WHITE, CAP = "FFFFFF", "5B4F60"
W, H = 40.0, 27.0
TITLE_PT, AUTHOR_PT, SUP_PT = 80, 40, 34
SEC_PT, SUB_PT, BODY_PT, SMALL_PT, CAP_PT = 48, 32, 26, 24, 20
PAD = 0.32  # inner padding of a section panel
SEC_BAR = 0.95


def template_assets() -> dict[str, Path]:
    """Northeastern/Khoury logo and seal from the course template (image5.png = Picture 6, image6.png = Picture 7)."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    out = {}
    with zipfile.ZipFile(TEMPLATE) as z:
        for key, name in (("logo", "ppt/media/image5.png"), ("seal", "ppt/media/image6.png")):
            p = ASSETS / f"{key}.png"
            p.write_bytes(z.read(name))
            out[key] = p
    q = ASSETS / "qr_repo.png"
    segno.make(REPO_URL, error="m").save(q, scale=24, border=2, dark="#" + DARK, light="#FFFFFF")
    out["qr"] = q
    return out


def trace_quotes() -> dict:
    meta = json.loads((ROOT / "results" / "m2" / "analysis_meta.json").read_text(encoding="utf-8"))
    want = {meta["trace_blind_follow"]: "A", meta["trace_correct_override"]: "D"}
    eps = {}
    with open(ROOT / "results" / "m2" / "grid" / "episodes_qwen25vl7b-awq.jsonl", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["episode_id"] in want:
                eps[want[e["episode_id"]]] = e
    a, d = eps["A"], eps["D"]
    a_text = a["messages"][2]["content"].split("\n")[0].strip()
    d_first = d["messages"][2]["content"].split("\n")[0].strip()
    d_last = [m for m in d["messages"] if m["role"] == "assistant"][-1]["content"].split("\n")[0].strip()
    calls = [ev["tool"] for ev in d["events"]] if isinstance(d["events"], list) else []
    names = {"detect_objects": "re-query", "second_detector": "OWLv2", "zoom_in": "zoom"}
    assert a["answer"] == a["tool_count"] and d["correct"]
    return {"a_text": a_text, "a_answer": a["answer"], "d_first": d_first, "d_last": d_last, "d_answer": d["answer"],
            "d_calls": [names[c] for c in calls], "gt": d["gt_count"], "tool": d["tool_count"],
            "caption": meta["trace_correct_override_caption"], "image_id": d["image_id"], "rate": d["rate"]}


def section(slide, x, y, w, h, title: str) -> Stack:
    add_rect(slide, x, y, w, h, WHITE, name=f"panel {title}")
    bar = add_rect(slide, x, y, w, SEC_BAR, BAR, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12, name=f"bar {title}")
    shape_text(bar, [P([Run(title, b=True)], size=SEC_PT, color=WHITE, align="c")], margin=0.05)
    return Stack(x + PAD, y + SEC_BAR + 0.3, w - 2 * PAD, y + h - PAD)


def put(slide, st: Stack, paras, label: str, gap_after: float = 0.0, fill: str | None = None, margin: float = 0.0,
        x: float | None = None, w: float | None = None):
    w = st.w if w is None else w
    x = st.x if x is None else x
    h = block_height(paras, w - 2 * margin) + 2 * margin
    y = st.take(h, label)
    add_text(slide, x, y, w, h, paras, fill=fill, margin=margin, name=label)
    st.gap(gap_after)
    return y, h


def sub(text: str, size=SUB_PT, color=PURPLE, after=4):
    return P([Run(text, b=True)], size=size, color=color, space_after=after)


def bullet(runs, size=BODY_PT, after=6, char="•", color=DARK, bcolor=LIGHT, indent=0.36):
    return P(runs, size=size, color=color, bullet=char, bullet_color=bcolor, indent=indent, space_after=after)


def build(extra: dict | None = None) -> Path:
    extra = extra or {}
    N = m2_numbers.load()
    m2_numbers.write_provenance(N)
    figs = FM.build_all()
    assets = template_assets()
    tq = trace_quotes()

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(BG)

    # ------------------------------------------------------------------ header (top 15% of the height)
    slide.shapes.add_picture(str(assets["logo"]), Inches(0.5), Inches(1.05), width=Inches(5.8))
    slide.shapes.add_picture(str(assets["seal"]), Inches(36.75), Inches(0.55), width=Inches(2.75))
    title = "Do Vision-Language Agents Know When to Distrust Their Tools?"
    assert text_width_in(title, TITLE_PT, bold=True) < 29.8, "title would wrap"
    add_text(slide, 6.6, 0.4, 30.0, 1.4, [P([Run(title, b=True)], size=TITLE_PT, color=DARK, align="c")],
             name="title")
    add_text(slide, 6.6, 1.85, 30.0, 0.75,
             [P("Team #41 · Khushal Trivedi · Khoury College of Computer Sciences, Northeastern University",
                size=AUTHOR_PT, color=DARK, align="c")], name="authors")
    add_text(slide, 6.6, 2.65, 30.0, 0.65, [P("Supervised by: Prof. Ryan Rad", size=SUP_PT, color=PURPLE, align="c")],
             name="supervisor")

    top, bottom = 3.75, H - 0.45
    c1x, c1w = 0.5, 8.2
    c2x, c2w = c1x + c1w + 0.4, 9.2
    c3x = c2x + c2w + 0.4
    c3w = W - 0.5 - c3x
    assert abs(c3w - 2 * PAD - FM.BF_POSTER_W) < 0.05, (c3w, FM.BF_POSTER_W)

    # ------------------------------------------------------------------ 1. Introduction & Objectives
    st = section(slide, c1x, top, c1w, bottom - top, "1. Introduction & Objectives")
    st.extra = extra.get("c1", 0.0)
    put(slide, st, [sub("Problem"),
                    bullet("Agents pair a vision-language model (VLM) with tools such as object detectors, then "
                           "answer from the tool's output."),
                    bullet("Detectors fail: they miss objects, swap labels and add boxes that are not there."),
                    bullet("If the agent copies the tool, the tool's error becomes its answer.", after=0)],
        "problem", gap_after=0.3)
    put(slide, st, [P([Run("Question  ", b=True, color=PURPLE),
                       Run("When a detector is wrong at a controlled rate, does the agent rely on it less, check it, "
                           "and override it? Does that change as the agent's own vision gets weaker?", b=True)],
                      size=BODY_PT, color=DARK)], "question", gap_after=0.3, fill=TINT, margin=0.22)
    put(slide, st, [sub("Why it matters"),
                    bullet("Inspection, mapping and robotics agents run without a person checking each answer."),
                    bullet("Prior work tests binary or text-only tool errors on one model. We grade the error rate, "
                           "vary the domain, and measure whether the agent verifies.", after=0)],
        "why", gap_after=0.3)
    # domain strip: first manifest image per domain, with the pilot no-tool accuracy (familiarity, D-04b)
    put(slide, st, [sub("Three domains, falling familiarity", after=0)], "domains title", gap_after=0.12)
    tiles = [("coco", "COCO", "people, cars, boats"), ("aerial", "Aerial", "airplanes at airports"),
             ("industrial", "Industrial", "tube caps")]
    gap = 0.2
    tw = (st.w - 2 * gap) / 3
    th = tw * 3 / 4
    y0 = st.take(th, "tiles")
    for k, (d, name, obj) in enumerate(tiles):
        x = st.x + k * (tw + gap)
        slide.shapes.add_picture(str(figs[f"tile_{d}"]), Inches(x), Inches(y0), width=Inches(tw), height=Inches(th))
    lab_h = 1.45
    y1 = st.take(lab_h, "tile labels")
    for k, (d, name, obj) in enumerate(tiles):
        x = st.x + k * (tw + gap)
        add_text(slide, x, y1 + 0.06, tw, lab_h, [
            P([Run(name, b=True)], size=SMALL_PT, color=DARK, align="c"),
            P(obj, size=CAP_PT, color=CAP, align="c", space_after=2),
            P([Run(N[f"fam_{d}"], b=True)], size=40, color=PURPLE, align="c")], name=f"tile label {d}")
    put(slide, st, [P(f"Qwen2.5-VL-7B counting accuracy with no tool (pilot, {N['n_pilot']} images per domain)",
                      size=CAP_PT, color=CAP, align="c")], "tiles caption", gap_after=0.3)
    put(slide, st, [sub("Hypotheses"),
                    P([Run("Blind-follow", b=True), Run(" = share of wrong-tool episodes where the final answer equals "
                                                         "the tool's wrong count.")], size=SMALL_PT, color=DARK,
                      space_after=8),
                    P([Run("H1  ", b=True, color=PURPLE), Run("Blind-follow stays flat as tool error rises from 0% "
                                                               "to 50%.")], size=BODY_PT, color=DARK, space_after=6),
                    P([Run("H2  ", b=True, color=PURPLE), Run("Blind-follow is highest where the VLM is weakest alone "
                                                               "(industrial).")], size=BODY_PT, color=DARK,
                      space_after=6),
                    P([Run("H3  ", b=True, color=PURPLE), Run("Self-check prompts help a little; verification tools help "
                                                               "most at high error, but agents call them in a minority "
                                                               "of wrong-tool episodes.")], size=BODY_PT, color=DARK)],
        "hypotheses")
    log = {"c1": st.log, "c1_left": round(st.left, 2), "c1_gaps": st.n_gaps}

    # ------------------------------------------------------------------ 2. Methods, Pipeline & Progress
    st = section(slide, c2x, top, c2w, bottom - top, "2. Methods, Pipeline & Progress")
    st.extra = extra.get("c2", 0.0)
    put(slide, st, [sub("Pipeline (one episode)", after=0)], "pipeline title", gap_after=0.15)
    log["pipeline"] = pipeline(slide, st, N)
    st.gap(0.3)
    put(slide, st, [sub("Design"),
                    bullet("COCO val2017, RF100-VL aerial-airport, RF100-VL tube (caps)", size=SMALL_PT, after=4),
                    bullet(f"{N['model_id'].split('/')[1]}, vLLM {N['vllm']}, Colab {N['gpu'].split()[-1]}, "
                           "temperature 0", size=SMALL_PT, after=4),
                    bullet("Paired: all 4 strategies see the same corrupted output", size=SMALL_PT, after=4),
                    bullet("Latin-square error types: 1/3 missed, swap, spurious per rate", size=SMALL_PT,
                           after=4),
                    bullet(f"OWLv2 tuned on held-out images: aerial exact {N['owl_aer_before']} → "
                           f"{N['owl_aer_after']}", size=SMALL_PT, after=4),
                    bullet(f"Config freeze ({N['freeze']}) locks model, prompts, data, tools", size=SMALL_PT,
                           after=0)], "design", gap_after=0.25)
    ck = dict(char="✓", bcolor="00A35A", size=SMALL_PT, after=4)
    put(slide, st, [sub("What's working"),
                    bullet([Run(f"{N['n_episodes']} episodes", b=True),
                            Run(f" = 3 domains x {N['n_img']} images x 3 rates x 4 strategies; {N['n_errors']} errors, "
                                f"{N['n_checks_ok']}/{N['n_checks']} integrity checks pass")], **ck),
                    bullet(f"Resumable Colab runs: the M2 grid took {N['wall_min']} min on a T4", **ck),
                    bullet("Corruption, parser, partition and stats unit-tested", **ck),
                    bullet("All tables and figures generated from the logs", **ck),
                    bullet("Solo project: all work by Khushal Trivedi", **{**ck, "after": 0})], "working")
    log["c2"], log["c2_left"], log["c2_gaps"] = st.log, round(st.left, 2), st.n_gaps

    # ------------------------------------------------------------------ 3. Results & Future Work
    st = section(slide, c3x, top, c3w, bottom - top, "3. Results & Future Work")
    put(slide, st, [P([Run(f"Preliminary: n={N['n_img']} images/domain; Holm-corrected tests not yet significant.",
                           b=True)], size=SMALL_PT, color=DARK, align="c")], "prelim note", gap_after=0.25,
        fill="EFE6F2", margin=0.1)
    put(slide, st, [P([Run("H1 unclear: ", b=True, color=PURPLE),
                       Run("blind-follow drops as the error grows, but large errors are still copied", b=True)],
                      size=28, color=DARK)], "bf title", gap_after=0.05)
    yb = st.take(FM.BF_POSTER_H, "bf figure")
    slide.shapes.add_picture(str(figs["bf_poster"]), Inches(st.x), Inches(yb), width=Inches(FM.BF_POSTER_W))
    put(slide, st, [P(f"Bars: 95% cluster-bootstrap CIs over images. All {N['n_slopes']} slopes are negative "
                      f"({N['slope_min']} to {N['slope_max']} per wrong object; CI excludes 0 in "
                      f"{N['n_slopes_ci_excl0']} of {N['n_slopes']}). At 4 wrong objects in aerial, agents still copy the "
                      f"tool in {N['aer_d4_bf']} of episodes ({N['aer_d4_img']} images). Gray dashed: the model's own "
                      f"no-tool answer already equals the tool count (COCO {N['coinc_coco']}%, aerial "
                      f"{N['coinc_aerial']}%, industrial {N['coinc_industrial']}% of wrong-tool pairs).",
                      size=CAP_PT, color=CAP)], "bf caption", gap_after=0.25)

    # two sub-columns below the H1 figure
    lx, lw = st.x, FM.PART_POSTER_W
    rx = lx + lw + 0.35
    rw = st.x + st.w - rx
    left = Stack(lx, st.y, lw, st.bottom)
    right = Stack(rx, st.y, rw, st.bottom)

    # left: failure split (professor feedback) + compact table
    put(slide, left, [P([Run("H3 not supported: ", b=True, color=PURPLE),
                         Run("the D tools do not lower blind-follow", b=True)], size=28, color=DARK)],
        "partition title", gap_after=0.05)
    from PIL import Image as _Im
    pim = _Im.open(figs["partition_poster"])
    ph = FM.PART_POSTER_W * pim.size[1] / pim.size[0]
    yp = left.take(ph, "partition figure")
    slide.shapes.add_picture(str(figs["partition_poster"]), Inches(lx), Inches(yp), width=Inches(FM.PART_POSTER_W))
    put(slide, left, [P(f"A vs D blind-follow: all McNemar p ≥ {N['p_AD_min']}. Deferred = verified, saw contradicting "
                        "evidence, still gave the tool's count. Read OWLv2-only against its false alarms.",
                        size=CAP_PT, color=CAP)], "partition caption", gap_after=0.22)
    put(slide, left, [P([Run("H2 not supported: ", b=True, color=PURPLE),
                         Run("industrial copies least, rejects most", b=True)], size=28, color=DARK)],
        "table title", gap_after=0.08)
    log["table"] = table(slide, left, N)
    log["left"], log["left_left"] = left.log, round(left.left, 2)

    # right: key insights, trace example, final week
    put(slide, right, [P([Run("Key insights", b=True)], size=SUB_PT, color=PURPLE)], "insights title", gap_after=0.1)
    insights = [
        ("Verify by habit, not by need.",
         f"D calls zoom/OWLv2 as often on correct as on wrong tool outputs (wrong vs correct: aerial "
         f"{N['ver_wp_aerial']}% vs {N['ver_cp_aerial']}%, COCO {N['ver_wp_coco']}% vs {N['ver_cp_coco']}%, industrial "
         f"{N['ver_wp_industrial']}% vs {N['ver_cp_industrial']}%; every CI on the difference includes 0).", True),
        ("Seek, but don't use.",
         f"Aerial: in {N['aer_zoom_def']} of {N['aer_zoom_ev']} episodes where D's zoom crop showed the tool's error, D "
         f"still answered the tool's count (an example: {N['aer_zoom_img']} images).", False),
        ("The self-check prompt backfires.",
         f"COCO rejections of a correct tool double, {N['coco_os_A']}/{N['n_correct_cell']} → "
         f"{N['coco_os_B']}/{N['n_correct_cell']} (A → B); blind-follow does not drop (all p ≥ "
         f"{N['p_AB_min']}).", False),
        ("Agents misquote their tools.",
         f"{N['mis_pct']} of D episodes ({N['mis_ep']}) state a tool count the tool never returned; {N['mis_owl']} "
         f"OWLv2 claims are wrong (all {N['hc_claims']} claims hand-checked).", True),
        ("Unfamiliar domain = blanket distrust.",
         f"Industrial rejects {N['os_range_industrial']} of correct tool outputs (aerial {N['os_range_aerial']}).",
         False),
    ]
    circ = 0.56
    for k, (head, body, expl) in enumerate(insights, 1):
        runs = [Run(head + " ", b=True)]
        if expl:
            runs.append(Run("(exploratory) ", i=True, color=CAP, size=CAP_PT))
        paras = [P(runs, size=SMALL_PT, color=DARK, space_after=1), P(body, size=CAP_PT + 1, color=DARK)]
        th = block_height(paras, rw - circ - 0.2)
        y = right.take(max(th, circ), f"insight {k}")
        c = add_rect(slide, rx, y + 0.02, circ, circ, PURPLE, shape=MSO_SHAPE.OVAL, name=f"insight num {k}")
        shape_text(c, [P([Run(str(k), b=True)], size=28, color=WHITE, align="c")], margin=0)
        add_text(slide, rx + circ + 0.2, y, rw - circ - 0.2, th, paras, name=f"insight {k}")
        right.gap(0.1)
    right.gap(0.06)
    log["trace"] = trace_block(slide, right, figs, tq)
    right.gap(0.22)
    log["future"] = future_block(slide, right, assets, N)
    log["right"], log["right_left"] = right.log, round(right.left, 2)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "poster_m2.pptx"
    prs.save(out)
    (OUT / "poster_layout_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    return out


def pipeline(slide, st: Stack, N) -> list:
    """Vertical pipeline: question -> corrupted detector -> strategies A-D -> logged trace -> outcome partition."""
    from vlmtrust.metrics import figures as F

    log = []
    x, w = st.x, st.w
    arrow_h = 0.34

    def box(title: str, body: list, h: float, label: str, fill=TINT):
        y = st.take(h, label)
        add_rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, line=PALE, line_w=1.5,
                 name=label)
        add_text(slide, x + 0.22, y + 0.12, w - 0.44, 0.5, [P([Run(title, b=True)], size=SMALL_PT + 2, color=DARK)],
                 name=label + " title")
        return y

    def arrow(label: str):
        y = st.take(arrow_h, label)
        a = add_rect(slide, x + w / 2 - 0.3, y + 0.04, 0.6, arrow_h - 0.08, LIGHT, shape=MSO_SHAPE.DOWN_ARROW,
                     name=label)
        return a

    y = box("1  Image + counting question", [], 1.12, "step question")
    add_text(slide, x + 0.22, y + 0.56, w - 0.44, 0.6, [P([Run("“How many tube caps are in this image?”", i=True),
                                                          Run("  key: GT boxes")],
                                                         size=CAP_PT, color=DARK)], name="step question body")
    arrow("arrow 1")
    y = box(f"2  Simulated detector, {N['rates'].replace('/', ' / ')}% of objects wrong", [], 1.58, "step detector")
    chips = [("missed object", F.PROV_COLOR["missed"]), ("swapped label", F.PROV_COLOR["swapped"]),
             ("spurious box", F.PROV_COLOR["spurious"])]
    cx = x + 0.22
    for txt, col in chips:
        cw = text_width_in(txt, CAP_PT) + 0.7
        add_rect(slide, cx, y + 0.66, 0.32, 0.32, None, line=col.lstrip("#"), line_w=4, name=f"chip {txt}")
        add_text(slide, cx + 0.42, y + 0.6, cw, 0.45, [P(txt, size=CAP_PT, color=DARK)], name=f"chip label {txt}")
        cx += cw + 0.15
    add_text(slide, x + 0.22, y + 1.06, w - 0.44, 0.5,
             [P("Same output for every strategy (paired, fixed seed)", size=CAP_PT, color=CAP)], name="step detector note")
    arrow("arrow 2")
    strat = [("A", "fixed pipeline: detect, then answer"), ("B", "ReAct agent + self-check prompt"),
             ("C", "B + re-query the detector"), ("D", "C + zoom tool + OWLv2 detector")]
    row_h = 0.44
    y = box("3  Agent strategy (max 5 tool calls)", [], 0.68 + row_h * 4 + 0.12, "step strategies")
    for k, (s, txt) in enumerate(strat):
        yy = y + 0.66 + k * row_h
        c = add_rect(slide, x + 0.22, yy, 0.42, 0.42, BAR, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.2,
                     name=f"strategy chip {s}")
        shape_text(c, [P([Run(s, b=True)], size=CAP_PT + 2, color=WHITE, align="c")], margin=0)
        add_text(slide, x + 0.78, yy - 0.01, w - 1.0, 0.45, [P(txt, size=CAP_PT + 1, color=DARK)],
                 name=f"strategy text {s}")
    arrow("arrow 3")
    y = box("4  Logged trace", [], 1.08, "step trace")
    add_text(slide, x + 0.22, y + 0.54, w - 0.44, 0.5,
             [P("One JSONL record: every message, tool call and return", size=CAP_PT,
                color=DARK)], name="step trace body")
    arrow("arrow 4")
    outs = [("correct override", F.SLOTS[0]), ("blind-follow, never verified", F.SLOTS[1]),
            ("blind-follow, verified but deferred", F.SLOTS[2]), ("other wrong number", F.SLOTS[5])]
    y = box("5  Outcome partition (sums to 100%)", [], 0.62 + 0.38 * 4 + 0.48, "step outcome")
    for k, (txt, col) in enumerate(outs):
        yy = y + 0.62 + k * 0.38
        add_rect(slide, x + 0.22, yy + 0.06, 0.3, 0.3, col.lstrip("#"), name=f"outcome sq {k}")
        add_text(slide, x + 0.65, yy, w - 0.9, 0.42, [P(txt, size=CAP_PT, color=DARK)], name=f"outcome {k}")
    add_text(slide, x + 0.22, y + 0.62 + 0.38 * 4 + 0.0, w - 0.44, 0.42,
             [P("Correct tool (0%): accept, or reject (over-skeptical)", size=CAP_PT, color=CAP)], name="outcome note")
    return st.log


def table(slide, st: Stack, N) -> list:
    """Compact table from key_numbers_poster.md: accuracy, blind-follow, rejection of a correct tool, A-D, plus the
    no-tool coincidence reference, per domain (familiarity from the pilot in the row label)."""
    doms = [("coco", "COCO"), ("aerial", "Aerial"), ("industrial", "Industrial")]
    groups = [("accuracy", "Accuracy"), ("blind_follow", "Blind-follow"), ("over_skepticism", "Rejects correct tool")]
    nrow, ncol = 2 + len(doms), 1 + 4 * len(groups) + 1
    lab_w, ref_w = 2.0, 1.1
    cw = (st.w - lab_w - ref_w) / (4 * len(groups))
    rh = [0.46, 0.4] + [0.47] * len(doms)
    h = sum(rh)
    y = st.take(h, "table")
    gf = slide.shapes.add_table(nrow, ncol, Inches(st.x), Inches(y), Inches(st.w), Inches(h))
    gf.name = "results table"
    t = gf.table
    t.first_row = False
    t.horz_banding = False
    t.columns[0].width = Inches(lab_w)
    for j in range(1, ncol - 1):
        t.columns[j].width = Inches(cw)
    t.columns[ncol - 1].width = Inches(ref_w)
    for i, hgt in enumerate(rh):
        t.rows[i].height = Inches(hgt)

    def cell(i, j, text, size=CAP_PT, b=False, color=DARK, fill=WHITE, align="c"):
        c = t.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(fill)
        c.margin_left = c.margin_right = Inches(0.04)
        c.margin_top = c.margin_bottom = Inches(0.02)
        from pptx.enum.text import MSO_ANCHOR
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = c.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        from pptx.enum.text import PP_ALIGN
        p.alignment = {"c": PP_ALIGN.CENTER, "l": PP_ALIGN.LEFT}[align]
        for k, line in enumerate(text.split("\n")):
            if k:
                p = tf.add_paragraph()
                p.alignment = {"c": PP_ALIGN.CENTER, "l": PP_ALIGN.LEFT}[align]
            r = p.add_run()
            r.text = line
            r.font.name = "Calibri"
            r.font.size = Pt(size)
            r.font.bold = b
            r.font.color.rgb = rgb(color)

    hdr = "E6DDEA"
    cell(0, 0, "", fill=hdr)
    cell(1, 0, "no-tool acc.", size=CAP_PT - 2, color=CAP, fill=hdr)
    for g, (key, name) in enumerate(groups):
        j0 = 1 + 4 * g
        t.cell(0, j0).merge(t.cell(0, j0 + 3))
        cell(0, j0, name, size=CAP_PT - 1, b=True, fill=hdr)
        for k, s in enumerate("ABCD"):
            cell(1, j0 + k, s, b=True, fill=hdr)
    t.cell(0, ncol - 1).merge(t.cell(1, ncol - 1))
    cell(0, ncol - 1, "No-tool\ncoincid.", size=CAP_PT - 2, b=True, fill=hdr)
    for i, (d, name) in enumerate(doms):
        row = 2 + i
        cell(row, 0, f"{name}  {N['fam_' + d]}", b=True, align="l")
        for g, (key, _) in enumerate(groups):
            vals = [N[f"{key}_{d}_{s}"] for s in "ABCD"]
            for k, v in enumerate(vals):
                star = "*" if (key == "over_skepticism" and d == "industrial" and k == 1) else ""
                cell(row, 1 + 4 * g + k, f"{v}{star}", size=CAP_PT + 2, fill="FFFFFF" if g % 2 == 0 else "F8F5F9")
        cell(row, ncol - 1, f"{N['coinc_' + d]}", size=CAP_PT + 2, color=CAP)
    put(slide, st, [P(f"% of episodes: {N['n_wrong_cell']} wrong-tool and {N['n_correct_cell']} correct-tool (0% error) "
                      f"per cell; 95% CIs span {N['ci_width_min']}-{N['ci_width_max']} points. *Truncated reply parsed "
                      f"as {N['trunc_parsed']} ({N['trunc_episode']}); as no answer, {N['os_ind_B_trunc']}%.",
                      size=CAP_PT - 2, color=CAP)], "table note")
    return st.log


def trace_block(slide, st: Stack, figs, tq) -> list:
    put(slide, st, [P([Run("Example: ", b=True, color=PURPLE),
                       Run(f"same image, same wrong tool (GT {tq['gt']}, tool {tq['tool']})", b=True)],
                      size=SMALL_PT + 2, color=DARK)], "trace title", gap_after=0.1)
    iw = 4.6
    from PIL import Image as _Im
    im = _Im.open(figs["trace_image"])
    ih = iw * im.size[1] / im.size[0]
    tx, tw = st.x + iw + 0.25, st.w - iw - 0.25
    paras = [P([Run("A  fixed pipeline", b=True, color=PURPLE)], size=CAP_PT + 1, space_after=1),
             P([Run(f"“{tq['a_text']}”", i=True)], size=CAP_PT, color=DARK, space_after=1),
             P([Run(f"→ {tq['a_answer']}: blind-follow", b=True)], size=CAP_PT, color="C2410C", space_after=7),
             P([Run("D  + zoom/OWLv2", b=True, color=PURPLE)], size=CAP_PT + 1, space_after=1),
             P([Run("“…only detects 4 tube caps, but there are 8 visible in the image.”", i=True)],
               size=CAP_PT, color=DARK, space_after=1),
             P(" → ".join(tq["d_calls"]), size=CAP_PT, color=CAP, space_after=1),
             P([Run(f"→ {tq['d_answer']}: correct override", b=True)], size=CAP_PT, color="1D4ED8")]
    assert "only detects 4 tube caps, but there are 8 visible in the image." in tq["d_first"]
    th = block_height(paras, tw)
    h = max(ih + 0.45, th)
    y = st.take(h, "trace body")
    slide.shapes.add_picture(str(figs["trace_image"]), Inches(st.x), Inches(y), width=Inches(iw))
    # box legend under the image
    from vlmtrust.metrics import figures as F
    lx = st.x
    for txt, col, dash in (("tool box", F.PROV_COLOR["correct"], None), ("missed by the tool", F.PROV_COLOR["missed"],
                                                                        "dash")):
        add_rect(slide, lx, y + ih + 0.1, 0.28, 0.28, None, line=col.lstrip("#"), line_w=3.5, name=f"legend {txt}")
        add_text(slide, lx + 0.36, y + ih + 0.04, 2.6, 0.4, [P(txt, size=CAP_PT - 2, color=DARK)], name=f"legend t {txt}")
        lx += text_width_in(txt, CAP_PT - 2) + 0.75
    add_text(slide, tx, y, tw, th, paras, name="trace text")
    put(slide, st, [P([Run(tq["caption"], i=True)], size=CAP_PT, color=DARK)], "trace caption")
    return st.log


def future_block(slide, st: Stack, assets, N) -> list:
    qr = 2.05
    tw = st.w - qr - 0.25
    paras = [P([Run("Final week (Dec 7-14)", b=True)], size=SUB_PT - 2, color=PURPLE, space_after=4)]
    items = [f"Full grid: {N['man_coco']} images/domain ({N['man_aerial']} aerial), 4 rates, reuses M2",
             "Real Grounding DINO outputs as the tool",
             "Diffusion-edited stale-tool images, controls, edit test",
             "Second model family through an API",
             "Final NeurIPS-style report and repo"]
    paras += [bullet(t, size=CAP_PT + 1, after=1, indent=0.3) for t in items]
    paras.append(P([Run("Code: ", b=True), Run("github.com/Khushal070/vlm-agent-reliability")], size=CAP_PT + 1,
                   color=PURPLE, space_before=4))
    h = max(block_height(paras, tw), qr + 0.1)
    y = st.take(h, "future")
    add_text(slide, st.x, y, tw, h, paras, name="future work")
    qx = st.x + st.w - qr
    slide.shapes.add_picture(str(assets["qr"]), Inches(qx), Inches(y + 0.05), width=Inches(qr), height=Inches(qr))
    return st.log


def build_balanced() -> Path:
    """Two passes: the first measures each side column's spare height, the second spreads it over that column's gaps."""
    build()
    log = json.loads((OUT / "poster_layout_log.json").read_text(encoding="utf-8"))
    extra = {c: max(0.0, log[f"{c}_left"] - 0.05) / max(1, log[f"{c}_gaps"]) for c in ("c1", "c2")}
    return build(extra)


if __name__ == "__main__":
    print(build_balanced())
    print((OUT / "poster_layout_log.json").read_text(encoding="utf-8"))
