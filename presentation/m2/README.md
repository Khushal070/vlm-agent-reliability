# Poster, video slides and script

Build scripts for the poster and the video slides that present the preliminary analysis in `results/m2/`.
Every number on these items is read from `results/` at build time. Nothing is typed by hand (DECISIONS.md D-35).

## Build (Windows, repo root)

```
pip install -r requirements-presentation.txt
python presentation/m2/m2_numbers.py        # numbers + sources -> out/numbers_used.md
python presentation/m2/build_poster.py      # out/poster_m2.pptx (40 x 27 in, editable)
python presentation/m2/build_slides.py      # out/slides_m2.pptx (16:9, script in speaker notes)
python presentation/m2/export.py            # out/poster_m2.png (250 PPI) + out/slides_png/ via PowerPoint
python presentation/m2/script_timing.py     # per-slide timings and word counts of video_script.md
python presentation/m2/check_numbers.py     # every number on poster, slides, script vs results/ -> out/number_check.md
```

Needs: PowerPoint 16 (export runs through COM, no LibreOffice), the Calibri fonts, and the gitignored
`docs/course/` folder (template logo and headshot). `out/` is gitignored and fully rebuilt by these scripts.

## Files

| File | Purpose |
|---|---|
| `m2_numbers.py` | loads every presented number with its source file and column |
| `figures_m2.py` | re-renders the preliminary-analysis figures at poster and slide size from the same CSVs |
| `pptx_kit.py` | text measurement (real Calibri metrics) and layout helpers |
| `build_poster.py` | poster layout; fails if any column overflows |
| `build_slides.py` | 6 video slides; speaker notes come from `video_script.md` |
| `export.py` | PowerPoint export, 250 PPI fix, size and file-size check |
| `video_script.md` | the spoken script, one section per slide |
| `script_timing.py` | per-slide timings and word counts at 148 wpm |
| `check_numbers.py` | provenance check for every number |
