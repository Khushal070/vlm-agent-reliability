"""Export the poster to PNG (and the slides to PNGs for checking) with PowerPoint via COM, then verify the poster file.

Export path: Microsoft PowerPoint 16 (installed on this laptop) renders the .pptx itself through COM
(Slide.Export), so the PNG is exactly what PowerPoint shows. No LibreOffice. PowerPoint writes the PNG's pHYs field as
9842 px/m (249.99 dpi, truncated), so the file is re-saved with PIL at 250 dpi (9843 px/m = 250.01 dpi). Requirement
(m2_instructions.txt): PNG/JPG, landscape 40 x 27 in, >= 250 PPI, < 15 MB. If the PNG is over 15 MB, a JPG is written
instead.

Run from the repo root: python presentation/m2/export.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
W_IN, H_IN, PPI = 40, 27, 250
MAX_MB = 15.0


def ps_export(pptx: Path, out_dir: Path, width_px: int, height_px: int, prefix: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    script = f"""
$ErrorActionPreference = 'Stop'
$pp = New-Object -ComObject PowerPoint.Application
try {{
  $pres = $pp.Presentations.Open('{pptx}', $true, $false, $false)
  $i = 0
  foreach ($s in $pres.Slides) {{
    $i++
    $s.Export('{out_dir}\\{prefix}' + $i + '.png', 'PNG', {width_px}, {height_px})
  }}
  $pres.Close()
}} finally {{ $pp.Quit() }}
"""
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True,
                       text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return sorted(out_dir.glob(f"{prefix}*.png"), key=lambda p: int(p.stem[len(prefix):]))


def verify(path: Path) -> dict:
    im = Image.open(path)
    dpi = im.info.get("dpi", (None, None))
    mb = path.stat().st_size / 1024 / 1024
    w, h = im.size
    res = {"file": str(path), "pixels": [w, h], "inches": [W_IN, H_IN], "ppi_from_pixels": [w / W_IN, h / H_IN],
           "ppi_metadata": [round(float(dpi[0]), 2), round(float(dpi[1]), 2)] if dpi[0] else None,
           "megabytes": round(mb, 2), "landscape": w > h}
    res["ok"] = (w >= W_IN * PPI and h >= H_IN * PPI and abs(w / h - W_IN / H_IN) < 1e-3 and res["landscape"]
                 and res["ppi_metadata"] is not None and min(res["ppi_metadata"]) >= PPI and mb < MAX_MB)
    return res


def export_poster() -> dict:
    pptx = OUT / "poster_m2.pptx"
    tmp = OUT / "_export"
    for old in tmp.glob("*.png"):
        old.unlink()
    raw = ps_export(pptx, tmp, W_IN * PPI, H_IN * PPI, "poster")[0]
    im = Image.open(raw).convert("RGB")
    png = OUT / "poster_m2.png"
    im.save(png, dpi=(PPI, PPI), optimize=True)
    res = verify(png)
    if res["megabytes"] >= MAX_MB:
        jpg = OUT / "poster_m2.jpg"
        im.save(jpg, quality=92, dpi=(PPI, PPI), subsampling=0)
        res = verify(jpg)
    raw.unlink()
    preview = OUT / "poster_m2_preview.png"
    im.resize((2400, 1620), Image.LANCZOS).save(preview)
    (OUT / "poster_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def export_slides(width_px: int = 1920) -> list[Path]:
    pptx = OUT / "slides_m2.pptx"
    d = OUT / "slides_png"
    for old in d.glob("*.png"):
        old.unlink()
    return ps_export(pptx, d, width_px, round(width_px * 9 / 16), "slide")


if __name__ == "__main__":
    what = sys.argv[1:] or ["poster", "slides"]
    if "poster" in what:
        print(json.dumps(export_poster(), indent=1))
    if "slides" in what and (OUT / "slides_m2.pptx").exists():
        for p in export_slides():
            print(p)
