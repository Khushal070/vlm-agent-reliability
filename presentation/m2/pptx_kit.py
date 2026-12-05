"""Small layout helpers for the M2 poster and slides (python-pptx).

Text is measured with the real Calibri font files (PIL), wrapped greedily the way PowerPoint wraps, so blocks can be
stacked by measured height instead of guessed sizes. Everything is drawn as native, editable PowerPoint shapes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree
from PIL import ImageFont
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

FONT = "Calibri"
_FONT_FILES = {(False, False): "calibri.ttf", (True, False): "calibrib.ttf", (False, True): "calibrii.ttf",
               (True, True): "calibriz.ttf"}
_FONTS: dict = {}
LINE = 1.22  # Calibri single line height / font size (hhea ascender + descender + line gap = 2500/2048)
WRAP_SAFETY = 0.97  # wrap a little early so PowerPoint never wraps a line we did not count


def rgb(hexstr: str) -> RGBColor:
    return RGBColor.from_string(hexstr.lstrip("#"))


def _font(bold: bool, italic: bool):
    key = (bold, italic)
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(str(Path("C:/Windows/Fonts") / _FONT_FILES[key]), 200)
    return _FONTS[key]


def text_width_in(text: str, size_pt: float, bold=False, italic=False) -> float:
    return _font(bold, italic).getlength(text) * size_pt / 200 / 72


@dataclass
class Run:
    text: str
    b: bool = False
    i: bool = False
    color: str | None = None
    size: float | None = None


@dataclass
class Para:
    runs: list[Run]
    size: float = 24
    color: str = "000000"
    bullet: str | None = None  # bullet character, or None
    bullet_color: str | None = None
    indent: float = 0.0  # hanging indent (inches) for bullets
    space_after: float = 0.0  # points
    space_before: float = 0.0
    align: str = "l"
    line: float = 1.0  # line spacing multiple

    def height_in(self, width_in: float) -> float:
        return n_lines(self, width_in) * self.size * LINE * self.line / 72 + (self.space_after + self.space_before) / 72


def P(text_or_runs, **kw) -> Para:
    runs = [Run(text_or_runs)] if isinstance(text_or_runs, str) else [
        r if isinstance(r, Run) else Run(*r) if isinstance(r, tuple) else Run(r) for r in text_or_runs]
    return Para(runs=runs, **kw)


def n_lines(p: Para, width_in: float) -> int:
    """Greedy word wrap over mixed-style runs, in inches."""
    avail = (width_in - p.indent) * WRAP_SAFETY
    lines, cur = 1, 0.0
    for r in p.runs:
        size = r.size or p.size
        for k, chunk in enumerate(r.text.split("\n")):
            if k > 0:
                lines, cur = lines + 1, 0.0
            words = chunk.split(" ")
            for j, w in enumerate(words):
                piece = (" " if (j > 0 or cur > 0) and cur > 0 else "") + w
                wl = text_width_in(piece, size, r.b, r.i)
                if cur > 0 and cur + wl > avail:
                    lines += 1
                    cur = text_width_in(w, size, r.b, r.i)
                else:
                    cur += wl
    return lines


def block_height(paras: list[Para], width_in: float) -> float:
    return sum(p.height_in(width_in) for p in paras)


def _set_bullet(p, para: Para) -> None:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(para.indent))))
    pPr.set("indent", str(-Emu(Inches(para.indent))))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    if para.bullet_color:
        buClr = etree.SubElement(pPr, qn("a:buClr"))
        etree.SubElement(buClr, qn("a:srgbClr")).set("val", para.bullet_color)
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Segoe UI Symbol" if para.bullet in ("\u2713",) else "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", para.bullet)


def add_text(slide, x, y, w, h, paras: list[Para], anchor: str = "t", name: str | None = None, fill: str | None = None,
             margin: float = 0.0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if fill:
        tb.fill.solid()
        tb.fill.fore_color.rgb = rgb(fill)
    for k, para in enumerate(paras):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[para.align]
        p.line_spacing = para.line
        p.space_after = Pt(para.space_after)
        p.space_before = Pt(para.space_before)
        if para.bullet:
            _set_bullet(p, para)
        for r in para.runs:
            run = p.add_run()
            run.text = r.text
            f = run.font
            f.name = FONT
            f.size = Pt(r.size or para.size)
            f.bold = r.b
            f.italic = r.i
            f.color.rgb = rgb(r.color or para.color)
    return tb


def add_rect(slide, x, y, w, h, fill: str, shape=MSO_SHAPE.RECTANGLE, radius: float | None = None,
             line: str | None = None, line_w: float = 1.0, name: str | None = None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_w)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    s.text_frame.text = ""
    return s


def shape_text(s, paras: list[Para], anchor="m", margin=0.08):
    tf = s.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    for k, para in enumerate(paras):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[para.align]
        p.line_spacing = para.line
        p.space_after = Pt(para.space_after)
        for r in para.runs:
            run = p.add_run()
            run.text = r.text
            run.font.name = FONT
            run.font.size = Pt(r.size or para.size)
            run.font.bold = r.b
            run.font.italic = r.i
            run.font.color.rgb = rgb(r.color or para.color)


def add_line(slide, x1, y1, x2, y2, color: str, width_pt: float, dash: str | None = None, arrow: bool = False):
    from pptx.enum.shapes import MSO_CONNECTOR

    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width_pt)
    ln = c.line._get_or_add_ln()
    if dash:
        prst = etree.SubElement(ln, qn("a:prstDash"))
        prst.set("val", dash)
    if arrow:
        tail = etree.SubElement(ln, qn("a:tailEnd"))
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("len", "med")
    return c


@dataclass
class Stack:
    """Vertical cursor inside a column."""
    x: float
    y: float
    w: float
    bottom: float
    log: list = field(default_factory=list)
    extra: float = 0.0  # added to every gap; set from the first pass so spare height is spread evenly
    n_gaps: int = 0

    def take(self, h: float, label: str = "") -> float:
        y0 = self.y
        self.y += h
        self.log.append((label, round(y0, 2), round(h, 2)))
        if self.y > self.bottom + 1e-6 and not os.environ.get("LAYOUT_DEBUG"):
            raise ValueError(f"column overflow at '{label}': {self.y:.2f} > {self.bottom:.2f} in")
        return y0

    def gap(self, h: float) -> None:
        if h > 0:
            self.y += h + self.extra
            self.n_gaps += 1

    @property
    def left(self) -> float:
        return self.bottom - self.y
