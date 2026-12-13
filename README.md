# Do Vision-Language Agents Know When to Distrust Their Tools?

CS6180 Generative AI final project, Northeastern University. Khushal Trivedi.

This repository holds the code, the logged episodes and the analysis for a study of how a vision-language model (VLM) agent treats an object detector that is sometimes wrong. The agent answers counting questions ("How many airplanes are in this image?") on 166 images from COCO val2017 and two RF100-VL datasets (aerial-airport and tube). It gets a simulated detector output corrupted at 0, 10, 30 or 50% of the objects, under four strategies: a fixed pipeline (A), a self-check prompt (B), an agent that may re-query the detector (C), and an agent with a zoom tool and a second detector, OWLv2 (D). Qwen2.5-VL-7B-Instruct (AWQ) and Mistral Small 3.2 each ran the same 4,174 episodes: 2,656 in the main grid, plus a no-tool baseline, real Grounding DINO outputs and diffusion-edited stale-tool images. For Qwen, blind-follow (answering with a wrong tool count) fell significantly as the tool's count error grew in all 12 domain x strategy cells, against our prediction of a flat response. Qwen still over-trusted the tool: on aerial images the fixed pipeline repeated wrong counts 44 points [36, 52] more often than its own no-tool answers matched them. With zoom and OWLv2 (D), Qwen verified in 88% [83, 93] of wrong-tool industrial episodes, yet 15% [11, 20] verified, got contradicting evidence and still answered the tool's count, and at 0% error it rejected the correct count in 52% [38, 63] of industrial episodes. Familiarity did not order blind-follow as predicted: in D, blind-follow in the least familiar domain (industrial) was 38 points [27, 49] lower than in aerial. The self-check prompt lowered COCO accuracy by 13 points [6, 19] against the fixed pipeline. Real Grounding DINO errors were followed 54 points [35, 73] more often than matched simulated errors (COCO, strategy C, 24 images), and on industrial images under the fixed pipeline Mistral blind-followed 37 points [27, 46] more than Qwen. Brackets are 95% bootstrap CIs over images. Every number in this paragraph is from [results/final/key_numbers.csv](results/final/key_numbers.csv), which also gives the source file of each.

Report: [report/Khushal_Trivedi_CS6180_Final_Report.pdf](report/Khushal_Trivedi_CS6180_Final_Report.pdf)

## Repository structure

```
configs/            experiment.yaml (domains, error rates, corruption, detectors, agent budget),
                    models.yaml (model ids, pinned revisions, serving settings, OpenRouter spend cap),
                    prompts/ (exact prompt text for every strategy), frozen_*.json (config fingerprints)
docs/project/       submitted proposal (PDF and .tex) and DECISIONS.md
manifests/          the 166 study images with question, GT boxes and pixel hash; held-out OWLv2
                    calibration images; diffusion edit plan, hand-check decisions and kept edits
notebooks/          colab_runner.ipynb: every GPU stage (detectors, Qwen episodes, inpainting) on a Colab T4
src/vlmtrust/       the Python package (key modules below)
tests/              pytest unit tests, CPU only
results/            episode logs (one JSONL record per episode), tool outputs, pre-run checks,
                    and the final analysis in results/final/
report/             LaTeX source, figures, tables, number audit and the compiled PDF
presentation/m2/    build scripts for the poster and the video slides
```

Key modules in `src/vlmtrust/`:

```
config.py                     loads configs/*.yaml; VLMTRUST_RESULTS and VLMTRUST_DATA override the results and data folders
geometry.py                   boxes, IoU and the Qwen2.5-VL resize rule
data/build_manifest.py        image selection (2-20 targets), question generation, resizing; --prepare-only rebuilds the images
data/coco.py, data/rf100.py   COCO val2017 and RF100-VL downloads
detectors/run_cache.py        runs Grounding DINO and OWLv2 once per image and caches the raw outputs (GPU)
detectors/owl.py              OWLv2 as served to the agent (class-wise NMS, per-domain thresholds)
detectors/calibrate_owlv2.py  OWLv2 threshold calibration on held-out images
tools/corruption.py           corruption engine: missed objects, class swaps, spurious boxes, high or low confidence
tools/build_tool_outputs.py   corrupted detector output for every (image, error rate), seeded so all strategies see the same one
tools/toolbox.py              the agent's tools (detect_objects, zoom_in, second_detector), all served from cached outputs
agent/strategies.py           strategies A-D
agent/graph.py                LangGraph ReAct loop with a budget of 5 tool calls
agent/json_action.py          strict one-line JSON action format
agent/answer.py               final-answer parser
agent/episode.py              runs one episode and builds its JSONL record
agent/backend.py              OpenAI-compatible chat client (local vLLM server or OpenRouter)
serve/start.py                starts the Qwen vLLM server on Colab (serve/hf_server.py is a transformers fallback, unused)
run/run_episodes.py           resumable runner for the pilot, the main grid and the no-tool baseline
run/episode_log.py            append-only JSONL log; finished episodes are skipped on resume
run/freeze.py                 fingerprint of every setting that affects an episode; runs refuse a changed config
phase4/gdino_tool.py          real Grounding DINO outputs as the primary tool
phase4/diffusion.py           Stable Diffusion inpainting: stale-tool edits, background controls, hand-check sheet
phase4/edit_detect.py         the "Has this image been edited?" test
phase4/run4.py                runs the Grounding DINO and diffusion conditions on Qwen
phase4/openrouter.py          Mistral Small 3.2 through OpenRouter, with a hard spend cap in code
phase4/freeze4.py             fingerprints for the Grounding DINO, diffusion and second-model conditions
metrics/metrics.py            episode outcomes: blind-follow, correct override, over-skepticism, never-verified, verified-but-deferred
metrics/stats.py              bootstrap CIs over images and exact McNemar tests
final/run.py                  final analysis entry point: input hashes, integrity checks, tests, tables, figures, summary
final/analysis.py, boot.py    the computations and bootstrap primitives of the analysis plan (D-43)
final/figures.py              report figures, drawn from the CSVs in results/final/
final/summary.py              key_numbers.csv, key_numbers.md and M3_SUMMARY.md
```

## Setup

Python 3.12 on the laptop (the analysis ran on 3.12.10, Windows). The Colab runs used Python 3.13.18.

```
git clone https://github.com/Khushal070/vlm-agent-reliability.git
cd vlm-agent-reliability
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

The Mistral runs need an OpenRouter key. Put it in a `.env` file in the repo root (gitignored), never in code:

```
OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

Datasets (not in git; they go to `data/`):

- COCO val2017 (Lin et al., 2014), from images.cocodataset.org: the annotations zip and the selected images one by one.
- RF100-VL (Robicheaux et al., "Roboflow100-VL", NeurIPS 2025 Datasets and Benchmarks), datasets `aerial-airport` and `tube`, from the Hugging Face mirror `LibreYOLO/rf100-vl` (one .tar per dataset).

The manifests in `manifests/` are committed, so the selection does not need to be re-run. This command downloads only what the manifests need, re-creates the resized images under `data/images/`, and checks each image's pixel hash against its manifest:

```
python -m vlmtrust.data.build_manifest --prepare-only
```

Then run the unit tests on CPU:

```
pytest
```

Some tests read the images, so run `--prepare-only` first. The two context-length tests in `tests/test_context_budget.py` are skipped unless the pinned Qwen tokenizer is already in the local Hugging Face cache.

## How to reproduce

The raw Grounding DINO and OWLv2 outputs were cached once on Colab (cells 4 and 15) and are committed in `results/detector_cache/`. The Mistral runs, the freeze checks and the final analysis read them from there, so none of the three needs a GPU.

### Qwen episodes (Colab, T4 GPU)

Open `notebooks/colab_runner.ipynb` in Colab with a GPU runtime. Cell 1 points the results folder at Google Drive, so every episode is saved as soon as it finishes. Every stage is resumable: after a disconnect, re-run cells 1, 2, 3, 5 and 6, then the stage cell, and finished episodes are skipped. Cell numbers below are the labels in each cell's first comment line.

| Cell | Purpose |
|---|---|
| 1 | Mount Google Drive and set the results, data and model-cache paths |
| 2 | Clone or update the repository, install `requirements-gpu.txt` and `requirements-colab.txt`, record package versions |
| 3 | Re-create the resized study images from the manifests and check their pixel hashes |
| 4 | Run Grounding DINO and OWLv2 once per image and cache the raw outputs (needs the GPU free of the vLLM server) |
| 4c | Run OWLv2 on the 377 held-out calibration images for the threshold calibration (D-29) |
| 5 | Build the corrupted tool outputs, run the pre-run checks and the context-length check, check the config freeze (prints FREEZE OK) |
| 6 | Start the Qwen2.5-VL-7B-Instruct-AWQ server (vLLM, fp16) and run a self-test |
| 7 | No-tool pilot on 30 images per domain (familiarity) and the answer-parse check |
| 8 | Smoke test: A-D on 3 images per domain at 30% error, to check the action format and measure throughput |
| 9 | Package outputs for download |
| 10 | Main-grid subset (720 episodes, 20 images per domain, error 0/30/50%), reused verbatim by the full grid |
| 11 | Package the main-grid subset for download |
| 12 | Full grid (all images, error 0/10/30/50%, A-D) and the no-tool baseline |
| 13 | Real Grounding DINO condition |
| 14 | Package the full grid, baseline and Grounding DINO results for download |
| 15 | Generate the inpainting candidates, run OWLv2 on them and build the hand-check sheet (stops the vLLM server, since inpainting needs the GPU) |
| 16 | Build the kept-edit tool outputs, check the diffusion freeze, run the diffusion episodes (A-D, no-tool, edit detection) |
| 17 | Package the diffusion episodes and the kept edit images used by the Mistral runs for download |

Every inpainting candidate was hand-checked between cells 15 and 16. The decisions and the kept-edit manifests are committed in `manifests/diffusion/` (`python -m vlmtrust.phase4.diffusion apply` builds the manifests from the decisions). Copy the result folders from Drive into `results/`.

### Mistral Small 3.2 (laptop, OpenRouter)

The runs read the study images (`--prepare-only` above) and, for the diffusion condition, the kept edit images. Unzip `send_back_p4_kept_edits.zip` from cell 17 into `results/`. Then:

```
python -m vlmtrust.phase4.freeze4 --check-other-model   # every non-model setting matches the Qwen config
python -m vlmtrust.phase4.openrouter check-model        # catalog, endpoint and price check
python -m vlmtrust.phase4.openrouter key                # key usage and credit limit
python -m vlmtrust.phase4.openrouter dry-run            # 10 fixed episodes
python -m vlmtrust.phase4.openrouter plan               # projected cost per tier
python -m vlmtrust.phase4.openrouter run --through-tier 3
```

Tier 1 is the main grid and the no-tool baseline, tier 2 adds the Grounding DINO condition, tier 3 adds the diffusion episodes. The run stops before any request that could pass `spend_cap_usd` in `configs/models.yaml` ($4.50). The study spent $1.08 in total (`results/openrouter/run_meta.json`, every request in `results/openrouter/spend_ledger.jsonl`). The endpoint returned different trajectories for the same episode at temperature 0, so a re-run will not match the logged episodes exactly. The logs in `results/openrouter/` are the data the analysis uses.

### Final analysis (laptop, CPU)

The freeze checks confirm that the prompts, configs, manifests, tool outputs, served OWLv2 outputs and episode code match the ones the episodes ran with. Each must print the fingerprint in its `configs/frozen_*.json`.

```
python -m vlmtrust.run.freeze --check
python -m vlmtrust.phase4.freeze4 --stage gdino --check
python -m vlmtrust.phase4.freeze4 --stage diffusion --check
python -m vlmtrust.phase4.freeze4 --check-other-model
pytest tests/test_final.py
python -m vlmtrust.final.run
```

`final.run` checks the sha256 of all eight episode files, runs the integrity checks, computes every test in the analysis plan and writes tables, figures, `key_numbers.csv` and `M3_SUMMARY.md` under `results/final/`. `python -m vlmtrust.final.run --figures-only` redraws the figures from the CSVs already there. The trace figures also need the images in `data/images/`.

### Report

```
python -m vlmtrust.final.run --report-figures   # report/figures/
python report/build_tables.py                   # report/tables/ from the CSVs in results/final/
python report/check_numbers.py                  # checks every number in main.tex against results/final/ -> report/number_audit.csv
```

Compile `report/main.tex` with pdflatex and BibTeX (`pdflatex main`, `bibtex main`, then `pdflatex main` twice), or upload `report/overleaf_report.zip` to Overleaf. The style file `neurips_2026.sty` is in `report/`.

## Libraries and versions

Local analysis environment (laptop, Python 3.12.10), pinned in `requirements.txt`:

| Package | Version | Used for |
|---|---|---|
| numpy | 2.5.5 | bootstrap, statistics, corruption engine |
| Pillow | 13.0.0 | image resizing and zoom crops (pinned so pixel hashes match across machines) |
| PyYAML | 6.0.4 | configs and prompt files |
| requests | 2.34.2 | COCO and RF100-VL downloads |
| huggingface_hub | 2.6.0 | RF100-VL tars, tokenizer files for the context-length check |
| tqdm | 4.70.1 | huggingface_hub dependency |
| langgraph | 1.2.25 | agent loop |
| langchain-core | 1.9.0 | langgraph dependency |
| openai | 3.63.0 | OpenAI-compatible client for OpenRouter |
| python-dotenv | 1.2.4 | reads `OPENROUTER_API_KEY` from `.env` |
| matplotlib | 3.11.2 | figures |
| jinja2 | 3.1.6 | renders the chat template for the context-length check |
| tokenizers | 0.23.3 | token counts for the context-length check |
| pytest | 9.2.0 | unit tests |

Colab GPU environment (Tesla T4), as recorded in `results/*/run_meta_qwen25vl7b-awq.json` and `results/diffusion_edits/generation_meta.json`:

| Package | Version | Used for |
|---|---|---|
| vLLM | 0.34.0 | serving Qwen2.5-VL-7B-Instruct-AWQ in fp16 |
| torch | 2.14.0 | vLLM, detectors, inpainting |
| transformers | 5.22.2 | Grounding DINO, OWLv2, Qwen processor |
| accelerate | 1.16.0 | model loading |
| diffusers | 0.43.0 | Stable Diffusion inpainting (installed only in the inpainting runtime) |
| safetensors | 0.8.0 | inpainting weights |
| langgraph | 1.2.25 | agent loop |
| openai | 2.54.0 | client for the local vLLM server |
| Pillow | 13.0.0 | images |

Models:

| Model | Version and serving |
|---|---|
| Qwen/Qwen2.5-VL-7B-Instruct-AWQ | revision 536a35794df8831aa814970ee8f89eff577e7718, vLLM on Colab T4, fp16, temperature 0 |
| mistralai/mistral-small-3.2-24b-instruct (weights Mistral-Small-3.2-24B-Instruct-2506) | OpenRouter, pinned to the deepinfra/fp8 endpoint with no fallbacks, temperature 0 |
| IDEA-Research/grounding-dino-base | box threshold 0.35, text threshold 0.25 (official defaults) |
| google/owlv2-base-patch16-ensemble | per-domain thresholds from the held-out calibration |
| stable-diffusion-v1-5/stable-diffusion-inpainting | revision 8a4288a76071f7280aedbdb3253bdb9e9d5d84bb, fp16, DDIM, 50 steps |

The other requirements files:

| File | Purpose |
|---|---|
| `requirements-gpu.txt` | vLLM 0.34.0 for Colab; vLLM brings its own torch and transformers |
| `requirements-colab.txt` | CPU packages installed on Colab in the same pip call as `requirements-gpu.txt` |
| `requirements-diffusion.txt` | diffusers 0.43.0, installed only in the inpainting runtime (cell 15) |
| `requirements-hf.txt` | transformers fallback in case vLLM cannot run on the GPU. Not used: every Qwen episode ran on vLLM |
| `requirements-presentation.txt` | python-pptx, lxml and segno for the poster and slide build in `presentation/m2/` |

## Design decisions

[docs/project/DECISIONS.md](docs/project/DECISIONS.md) has one entry per design choice: the decision, the alternatives, the reason, the source (proposal, published work, our own pilot data, or a stated assumption) and what it affects. Values in `configs/experiment.yaml` and `configs/models.yaml` point back to their entry by id (for example D-20). D-43 is the analysis plan, fixed before any full-sample metric was computed, and D-44 records how it was implemented. Exact prompts are in `configs/prompts/` and `configs/prompts_phase4/`.

## Results

- `results/final/`: the final analysis. Start with `key_numbers.md` and `M3_SUMMARY.md`. `tests/` has one CSV per hypothesis test with CIs and Holm-adjusted p-values, `tables/` and `figures/` are the report's tables and figures with a CSV behind each figure, `qwen/` and `mistral/` hold per-condition metrics, `sensitivity/` the sensitivity analyses, `integrity/` the checks on every episode file, and `analysis_meta.json` the input hashes, freeze fingerprints and seeds.
- Episode logs, one JSONL record per episode with every message, tool call and return: Qwen in `results/{full,baseline,gdino,diffusion}/episodes_qwen25vl7b-awq.jsonl`, Mistral in `results/openrouter/{full,baseline,gdino,diffusion}/episodes_mistral-small-3.2.jsonl`. Each Qwen folder has its run metadata (model revision, package versions, GPU); the Mistral run metadata (endpoint, prices, commands, spend) is in `results/openrouter/run_meta.json`.
- `results/m2/`: the preliminary analysis of the first 720 Qwen main-grid episodes, used for the poster.
