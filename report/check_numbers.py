"""Check every number in report/main.tex (and the tables it inputs) against results/final/.

Each number in the body is matched, in this order, against:
  1. the CSV files named by the nearest "%@src" comment above it (scope ends at the
     next "%@src" or at a \\section / \\subsection heading),
  2. derived values computed here from those CSVs (sums and counts),
  3. numbers quoted from a logged episode named by "%@trace",
  4. design constants, each listed below with its source (proposal or DECISIONS.md),
  5. any CSV under results/final/ (reported as a warning: right value, wrong scope).
A number that matches none of these is a MISMATCH.

A number followed by "%" (or inside "[a, b]" right after one, or followed by "points")
is compared with 100 x the CSV value at the same number of decimals. Bare integers may
also match a percentage ("pct-int"), as in the percent tables. Rounding accepts both
half-up and half-to-even.

Also lints main.tex, the generated tables and references.bib: banned words and phrases,
the "not X, but Y" pattern, em and en dashes (Unicode and LaTeX "--"), question marks,
list environments, bold run-ins and \\paragraph.

Writes report/number_audit.csv (one row per number) and prints a summary.
Usage: python report/check_numbers.py
"""

import csv
import json
import re
import sys
from collections import Counter
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
FINAL = ROOT / "results" / "final"
MAIN = REPORT / "main.tex"
EPISODE_FILES = [ROOT / "results" / "full" / "episodes_qwen25vl7b-awq.jsonl"]

# Design constants: value as written -> source. Matched only after the scoped CSVs.
CONSTANTS = {
    "0": "error rate 0%, temperature 0, seed 0, oracle 0 (proposal; D-14)",
    "10": "error rate 10% (proposal)",
    "30": "error rate 30% (proposal); pilot size 30 images (D-04b)",
    "50": "error rate 50% (proposal); SD inference steps 50 (D-41)",
    "60": "images per domain (proposal)",
    "2": "minimum targets per image (proposal)",
    "20": "maximum targets per image (proposal)",
    "1": "k = max(1, round(rn)) (D-08)",
    "3": "3-image interpretation rule (D-32); 3 seeds per edit (D-36d)",
    "4": "4 error rates, 4 strategies, 4 hand-check criteria (proposal; D-36e)",
    "5": "tool-call budget (D-12); swap support 5 images (D-09b); provider image limit 5 (D-42); USD 5 budget",
    "32": "small-object threshold 32x32 px (D-05b, COCO definition)",
    "28": "Qwen image patch factor 28 px (D-07)",
    "1003520": "max pixels 1280x28x28 (D-07)",
    "56": "zoom crop minimum side 56 px (D-19)",
    "0.5": "IoU 0.5 (D-10); NMS IoU (D-29); H3c null rate 0.5 (D-43)",
    "0.1": "OWLv2 documentation threshold 0.1 (D-23)",
    "0.16": "OWLv2 threshold COCO and industrial (D-29)",
    "0.46": "OWLv2 threshold aerial (D-29)",
    "0.35": "Grounding DINO box threshold (D-23)",
    "0.25": "Grounding DINO text threshold (D-23)",
    "8": "inpainting mask growth 8 px (D-41)",
    "512": "inpainting window 512 px (D-41)",
    "7.5": "guidance scale 7.5 (D-41)",
    "22": "planned edits per domain (D-36c)",
    "396": "inpainting candidates (D-36d)",
    "1.5": "Stable Diffusion 1.5 (D-41)",
    "0.34.0": "vLLM version (D-20)",
    "3.2": "Mistral Small 3.2 (D-36a)",
    "2506": "Mistral Small 3.2 release 2506 (D-36a)",
    "16": "T4 memory 16 GB (D-20)",
    "32768": "max_model_len (D-21)",
    "4.50": "spend cap USD 4.50 (D-40)",
    "1.0": "repetition penalty 1.0 (D-14)",
    "1.05": "Qwen default repetition penalty (D-14)",
    "1024": "max tokens per turn (D-15)",
    "10000": "bootstrap resamples (D-17)",
    "95": "CI level 95% (D-17)",
    "0.05": "alpha 0.05 (D-43)",
    "0.001": "p-value display floor (report/build_tables.py)",
    "720": "M2 episodes seen before D-43 (D-43)",
    "27": "share of Qwen main grid seen before D-43, 720 / 2,656 (D-43)",
    "18": "Mistral main-grid episodes seen before D-43 (D-43)",
}

BANNED = [
    "delve", "crucial", "pivotal", "notably", "furthermore", "moreover", "additionally",
    "in conclusion", "it is worth noting", "plays a key role", "landscape", "comprehensive",
    "seamless", "leverage", "underscore", "showcase", "robust", "not only", "this highlights",
    "this demonstrates the importance of", "passionate", "excited to", "not just",
]

NUM_RE = re.compile(r"(?<![A-Za-z0-9.])(-?)(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)*)")
CSV_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?")


def fmts(v, d):
    """All accepted renderings of value v with d decimals."""
    out = set()
    q = Decimal(1).scaleb(-d)
    dv = Decimal(repr(float(v)))
    for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN):
        out.add(str(dv.quantize(q, rounding=mode)))
    out.add(f"{float(v):.{d}f}")
    norm = set()
    for s in out:
        if s.startswith("-") and Decimal(s) == 0:
            s = s[1:]
        norm.add(s)
    return norm


class Index:
    """Formatted renderings of every number in one or more CSV files."""

    def __init__(self):
        self.raw = {d: set() for d in range(5)}
        self.pct = {d: set() for d in range(3)}

    def add(self, v):
        for d in self.raw:
            self.raw[d] |= fmts(v, d)
        for d in self.pct:
            self.pct[d] |= fmts(100 * v, d)


_index_cache = {}


def csv_index(rel):
    if rel in _index_cache:
        return _index_cache[rel]
    path = FINAL / rel
    if not path.exists():
        sys.exit(f"%@src names a missing file: {rel}")
    idx = Index()
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            for cell in row:
                for m in CSV_NUM_RE.findall(cell):
                    try:
                        idx.add(float(m))
                    except ValueError:
                        pass
    _index_cache[rel] = idx
    return idx


def rows(rel):
    with open(FINAL / rel, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def derived_values():
    """Totals and counts computed from the CSVs, each with how it was computed."""
    out = {}

    def _add(d, k, label):
        d.setdefault(k, [])
        if label not in d[k]:
            d[k].append(label)

    t1 = rows("tables/tab1_data.csv")
    for col, label in (("images", "grid images"), ("kept_stale", "kept stale edits"),
                       ("kept_control", "kept control edits"), ("edit_pairs", "stale/control pairs")):
        _add(out, str(sum(int(r[col]) for r in t1)), f"{label}, sum over domains (tables/tab1_data.csv)")
    totals = {}
    for model in ("qwen", "mistral"):
        for stage in ("full", "baseline", "gdino", "diffusion"):
            n = sum(int(r[f"episodes_{model}_{stage}"]) for r in t1)
            totals[(model, stage)] = n
            _add(out, str(n), f"{stage} episodes per model, sum over domains (tables/tab1_data.csv)")
    per_model = {sum(n for (m, _), n in totals.items() if m == model) for model in ("qwen", "mistral")}
    for n in per_model:
        _add(out, str(n), "episodes per model, sum of the four stages (tables/tab1_data.csv)")
    h1 = rows("tests/H1.csv")
    for model in ("qwen", "mistral"):
        mr = [r for r in h1 if r["model"] == model]
        n_over = sum(1 for r in mr if float(r["bf_minus_coincidence_ci_low"]) > 0)
        _add(out, str(n_over), f"{model} H1 cells with over-trust CI above 0 (tests/H1.csv)")
        _add(out, str(len(mr)), f"{model} H1 cells (tests/H1.csv)")
    cal = [r for r in rows("qwen/full/calibration_slopes.csv")
           if r["x_axis"] == "realized_rate_per10pp" and r["images"] == "all images"]
    excl = sum(1 for r in cal if float(r["ci_low"]) > 0 or float(r["ci_high"]) < 0)
    _add(out, str(len(cal)), "Qwen realized-rate slopes (qwen/full/calibration_slopes.csv)")
    _add(out, f"none:{excl}", "Qwen realized-rate slopes whose CI excludes 0")
    tr = [r for r in rows("sensitivity/truncation.csv") if r["section"] == "affected_episode"]
    _add(out, str(len(tr)), "truncation-rule episodes (sensitivity/truncation.csv)")
    m4 = [r for r in rows("sensitivity/mistral_400.csv") if r["section"] == "excluded_count"]
    _add(out, str(sum(int(r["n_excluded"] or 0) for r in m4)), "excluded Mistral episodes (sensitivity/mistral_400.csv)")
    k1 = rows("sensitivity/h2_k1.csv")
    _add(out, str(len(k1)), "H2-k1 rows, both models (sensitivity/h2_k1.csv)")
    _add(out, str(sum(1 for r in k1 if r["labels_agree"] == "False")), "H2-k1 label changes (sensitivity/h2_k1.csv)")
    gk = rows("sensitivity/graded_k.csv")
    _add(out, str(len(gk)), "graded-k rows (sensitivity/graded_k.csv)")
    _add(out, str(sum(1 for r in gk if r.get("agree") == "False")), "graded-k disagreements (sensitivity/graded_k.csv)")
    h3b = rows("tests/H3b.csv")
    _add(out, str(len(h3b)), "H3b cells, both models (tests/H3b.csv)")
    # Total Mistral API spend: the last accounting entry of the OpenRouter run log,
    # cross-checked against the sum of the per-call spend ledger.
    meta = json.loads((ROOT / "results" / "openrouter" / "run_meta.json").read_text(encoding="utf-8"))
    spent = [c["spent_usd"] for c in meta["commands"] if c.get("cmd") == "accounting"][-1]
    ledger = ROOT / "results" / "openrouter" / "spend_ledger.jsonl"
    with open(ledger, encoding="utf-8") as f:
        ledger_sum = sum(json.loads(line).get("cost_usd") or 0 for line in f)
    if abs(ledger_sum - spent) > 0.005:
        sys.exit(f"spend mismatch: run_meta {spent} vs ledger {ledger_sum}")
    for v in fmts(spent, 2):
        _add(out, v, "Mistral API spend in USD (results/openrouter/run_meta.json, spend_ledger.jsonl)")
    return out


def trace_numbers(episode_id):
    for path in EPISODE_FILES:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if episode_id in line:
                    r = json.loads(line)
                    if r.get("episode_id") == episode_id:
                        return set(m for m in CSV_NUM_RE.findall(json.dumps(r)))
    sys.exit(f"%@trace names an episode that is not in the logs: {episode_id}")


def body_segments():
    """main.tex body with \\input files spliced in; yields (source, line_no, line)."""
    text = MAIN.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(text) if l.strip() == r"\begin{document}")
    end = next(i for i, l in enumerate(text) if l.strip() == r"\end{document}")
    for i in range(start + 1, end):
        line = text[i]
        m = re.match(r"\s*\\input\{([^}]+)\}", line)
        if m:
            sub = REPORT / (m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))
            yield ("push", None, None)
            for j, l in enumerate(sub.read_text(encoding="utf-8").splitlines(), 1):
                yield (sub.name, j, l)
            yield ("pop", None, None)
        else:
            yield ("main.tex", i + 1, line)


STRIP_CMDS = re.compile(
    r"\\(label|ref|eqref|cite|citep|citet|url|input|includegraphics|bibliography|bibliographystyle|"
    r"setlength|vspace|hspace|cmidrule)\*?(\[[^\]]*\])?(\([^)]*\))?(\{[^}]*\})?(\{[^}]*\})?")


def clean(line):
    line = re.sub(r"(?<!\\)%.*$", "", line)
    line = line.replace(r"\$", " USD ")
    line = re.sub(r"\\begin\{(tabular|adjustbox)\}\{[^}]*\}", " ", line)
    line = re.sub(r"\\(begin|end)\{\w+\}(\[[^\]]*\])?", " ", line)
    line = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", " ", line)
    line = re.sub(r"\\href\{[^}]*\}", " ", line)
    line = STRIP_CMDS.sub(" ", line)
    line = line.replace(r"$\times$", " x ").replace(r"\times", " x ")
    line = line.replace("$-$", "-").replace("$", "")
    line = line.replace(r"\%", "%").replace("~", " ")
    return line


def tokens(line):
    pct_spans = [(m.start(), m.end()) for m in re.finditer(r"%\s*\[[^\]]*\]", line)]
    for m in NUM_RE.finditer(line):
        s, e = m.start(), m.end()
        sign, body = m.group(1), m.group(2)
        after = line[e:e + 3]
        if after[:1].isalpha():
            continue  # 7B, 4th
        if re.match(r"-[A-Za-z]", after):
            continue  # 4-bit
        if s >= 2 and line[s] == "-" and line[s - 1].isalnum():
            continue
        if not sign and s >= 2 and line[s - 1] == "-" and line[s - 2].isalpha():
            continue  # D-43
        pct = line[e:e + 1] == "%" or bool(re.match(r"\s+(percentage\s+)?points", line[e:]))
        if any(a <= s < b for a, b in pct_spans):
            pct = True
        yield sign + body, pct, line[max(0, s - 40):e + 25].strip()


def match(tok, pct, scope, derived, trace, all_idx):
    plain = tok.replace(",", "")
    if plain.count(".") > 1:
        return ("constant", CONSTANTS[plain]) if plain in CONSTANTS else ("MISMATCH", "version-like string")
    d = len(plain.split(".")[1]) if "." in plain else 0
    unsigned = plain.lstrip("-")

    def look(idxs, modes):
        # Every scoped file is tried in the stricter mode before any file in a looser one.
        for mode in modes:
            for name, idx in idxs:
                if mode == "pct" and d in idx.pct and plain in idx.pct[d]:
                    return name, mode
                if mode == "pct-abs" and d in idx.pct and unsigned in {x.lstrip("-") for x in idx.pct[d]}:
                    return name, mode
                if mode == "raw" and d in idx.raw and plain in idx.raw[d]:
                    return name, mode
                if mode == "raw-abs" and d in idx.raw and unsigned in {x.lstrip("-") for x in idx.raw[d]}:
                    return name, mode
                if mode == "pct-int" and d == 0 and plain in idx.pct[0]:
                    return name, mode
        return None

    strict = ["pct", "pct-abs"] if pct else ["raw", "raw-abs"]
    scoped = [(f, csv_index(f)) for f in scope]
    r = look(scoped, strict)
    if r:
        return "scope", f"{r[0]} ({r[1]})"
    labels = derived.get(plain, []) or derived.get(unsigned, [])
    if labels:
        extra = [f"constant: {CONSTANTS[plain]}"] if plain in CONSTANTS else []
        return "derived", " | ".join(labels + extra)
    if plain in trace or unsigned in trace:
        return "trace", "quoted from the logged episode"
    if plain in CONSTANTS:
        return "constant", CONSTANTS[plain]
    if not pct and d == 0:
        r = look(scoped, ["pct-int"])
        if r:
            return "scope", f"{r[0]} ({r[1]})"
    r = look(all_idx, strict + (["pct-int"] if not pct and d == 0 else []))
    if r:
        return "WARN-out-of-scope", f"{r[0]} ({r[1]})"
    return "MISMATCH", ""


def lint():
    files = [MAIN] + sorted((REPORT / "tables").glob("*.tex")) + [REPORT / "references.bib"]
    res = {}
    main_raw = MAIN.read_text(encoding="utf-8")
    low = main_raw.lower()
    for w in BANNED:
        res[f"banned: {w}"] = len(re.findall(r"\b" + re.escape(w), low))
    res["pattern: not X, but Y"] = len(re.findall(r"\bnot\b[^.;:]{0,80}?,?\s+but\b", low))
    res["pattern: it's not"] = len(re.findall(r"it'?s not\b", low))
    for f in files:
        t = f.read_text(encoding="utf-8")
        res[f"em dash (U+2014) in {f.name}"] = t.count("\u2014")
        res[f"en dash (U+2013) in {f.name}"] = t.count("\u2013")
        res[f"LaTeX '--' in {f.name}"] = t.count("--")
    body = main_raw.split(r"\begin{document}", 1)[1]
    body_nc = "\n".join(re.sub(r"(?<!\\)%.*$", "", l) for l in body.splitlines())
    q = [m.start() for m in re.finditer(r"\?", body_nc)]
    res["question marks in body (quoted prompts expected)"] = len(q)
    res["itemize/enumerate lists in body (1 allowed)"] = len(re.findall(r"\\begin\{(itemize|enumerate)\}", body_nc))
    res["\\textbf in main.tex body"] = body_nc.count(r"\textbf")
    res["\\paragraph in main.tex body"] = body_nc.count(r"\paragraph")
    qctx = [body_nc[max(0, i - 50):i + 1].replace("\n", " ") for i in q]
    return res, qctx


def main():
    all_files = sorted(str(p.relative_to(FINAL)).replace("\\", "/") for p in FINAL.rglob("*.csv"))
    all_idx = [(f, csv_index(f)) for f in all_files]
    derived = derived_values()
    out_rows = []
    scope, trace = [], set()
    stack = []
    for src, ln, line in body_segments():
        if src == "push":
            stack.append((scope, trace))
            scope, trace = [], set()
            continue
        if src == "pop":
            scope, trace = stack.pop()
            continue
        m = re.match(r"\s*%@src\s+(.*)$", line)
        if m:
            scope = [] if m.group(1).strip() == "none" else m.group(1).split()
            for f in scope:
                csv_index(f)
            continue
        m = re.match(r"\s*%@trace\s+(.*)$", line)
        if m:
            trace = trace_numbers(m.group(1).strip())
            continue
        if re.match(r"\s*\\(section|subsection)\*?\{", line):
            scope, trace = [], set()
        for tok, pct, ctx in tokens(clean(line)):
            kind, note = match(tok, pct, scope, derived, trace, all_idx)
            out_rows.append({"file": src, "line": ln, "number": tok + ("%" if pct else ""),
                             "match": kind, "source": note, "context": ctx})
    with open(REPORT / "number_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "line", "number", "match", "source", "context"])
        w.writeheader()
        w.writerows(out_rows)
    c = Counter(r["match"] for r in out_rows)
    print(f"numbers checked: {len(out_rows)}")
    for k in ("scope", "derived", "trace", "constant", "WARN-out-of-scope", "MISMATCH"):
        print(f"  {k}: {c.get(k, 0)}")
    for r in out_rows:
        if r["match"] in ("MISMATCH", "WARN-out-of-scope"):
            print(f"  {r['match']}: {r['file']}:{r['line']} {r['number']} [{r['source']}] ... {r['context']}")
    res, qctx = lint()
    print("\nlint (all must be 0 except where noted):")
    for k, v in res.items():
        print(f"  {k}: {v}")
    for qc in qctx:
        print(f"    ? context: ...{qc}")
    bad = c.get("MISMATCH", 0) + sum(v for k, v in res.items()
                                     if not k.startswith(("question marks", "itemize")))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
