# Design decisions

One entry per design choice. Source codes: (1) submitted proposal, (2) published work or official docs, (3) measured in our own pilot or profiling (file given), (4) explicit assumption. "User" means a decision Khushal made during planning (Dec 4) and is recorded with its date.

Config values point back here by id (D-xx) in `configs/experiment.yaml` and `configs/models.yaml`.

---

## D-01 Task and scoring
- **Decision:** Counting questions ("How many X are in this image?") generated from ground-truth boxes. Scored by exact match and absolute error.
- **Alternatives:** Presence (yes/no) questions as in ToolGate; localization questions.
- **Why:** Counting turns tool error into a graded, measurable quantity (the tool count is off by exactly k), which is what the graded-error-rate design needs. Yes/no would only allow a binary right/wrong tool.
- **Source:** (1).
- **Affects:** Every metric.

## D-02 Domains and target classes
- **Decision:** COCO val2017 (person, car, boat), RF100-VL aerial-airport (airplane), RF100-VL tube (15ml cap), see D-04.
- **Alternatives:** Other COCO classes; other RF100-VL sets.
- **Why:** Proposal choice for COCO and aerial-airport. aerial-airport has a single class, "airplane" (`results/profiling/rf100_profile.json`).
- **Source:** (1), (3).
- **Affects:** Familiarity axis (H2).

## D-03 Seeds
- **Decision:** Every random draw uses a seed = first 63 bits of sha256("vlmtrust-v1" | parts), for example (image_id, "objects") or (image_id, rate, "corrupt").
- **Alternatives:** One global seed with a shared RNG stream.
- **Why:** Hash seeds do not depend on run order, concurrency, or how many images are processed, so the corrupted output for an (image, rate) is identical across strategies, models, reruns, and machines. The namespace string itself is arbitrary.
- **Source:** (4). If the namespace changed, different (but equally valid) random draws would result.
- **Affects:** Paired design, reproducibility.

## D-04 Industrial dataset: replacement of new-defects-in-wood (pivot from proposal)
- **Decision:** Use RF100-VL **tube**, target class **15ml cap**.
- **Why a replacement was needed:** RF100-VL Appendix R lists new-defects-in-wood under the **Other** domain, not Industrial. aerial-airport is confirmed under Aerial.
- **Search:** All 22 Industrial sets (Appendix R), minus 5 with tars over 400 MB (13-lkc01, defect-detection, fruitjes, l10ul502, truck-movement; assumption (4), download size on a laptop) and minus aircraft-turnaround-dataset (user, Dec 4: overlaps the aerial domain's object type). Profiled 16 sets (`results/profiling/rf100_profile.json`).
- **Criteria, fixed before looking:** (1) Industrial domain; (2) one class with at least 60 test-then-valid images holding 2-20 instances; (3) class is a concrete countable noun usable in the question and as a detector prompt; (4) 12 rendered GT samples show discrete, fully labeled instances; (5) tie-break: most qualifying images.
- **Outcome:**
  - Failed (2) or (3) on the name alone: recode-waste (material classes like "hard plastic"), water-meter (digits), asphaltdistressdetection (cracks/repairs), deeppcb (defect jargon like "mousebite"), 2024-frc ("note", ambiguous, and stacks are boxed as one "notes" object), needle-base-tip-min-max (0 qualifying).
  - -grccs "pedestal" (289 images) failed (3): the boxed objects are long metal bars, so the question would test vocabulary, not vision.
  - smd-components "capacitor" (86) passed (1)-(4) and wins the tie-break, but 53 of its 86 images have exactly 3 capacitors (the same PCB photographed repeatedly) and the rest have 8-10. Answering "3" every time scores 62%, and near-duplicates would inflate the image-level bootstrap.
  - tube "15ml cap" (61 images, counts spread 2-19) passes (1)-(4).
- **Final choice:** tube / 15ml cap. User decision (Dec 4) to override the tie-break, for the degenerate count distribution above.
- **Alternatives:** smd-components capacitor (tie-break winner), smd-components "capacitor footprint" (jargon), keeping new-defects-in-wood under a relabeled "Other/unfamiliar" domain.
- **Source:** (2) RF100-VL Appendix R; (3) profiling; user decision.
- **Affects:** H2 domain axis. Report this pivot in the Methodology section.

## D-04b Familiarity ordering and image shortfall
- **Decision:** The familiarity axis is ordered by **measured** no-tool accuracy from the pilot (`results/pilot/familiarity.csv`), not by the a-priori labels familiar/medium/unfamiliar. If tube's no-tool accuracy comes out above aerial-airport's, the datasets are not swapped. The axis is reordered and the report says so.
- **Image shortfall:** tube has 61 qualifying images (1 spare). Any image exclusion is listed in `configs/experiment.yaml: image_exclusions` with a reason and logged to `manifests/exclusions.jsonl`. If a domain drops below 60, the remaining images are used and the count is reported.
- **Source:** User decisions (Dec 4); (1) for familiarity = no-tool accuracy.
- **Affects:** H2 tests, sample size per domain.

## D-05 Image selection and order
- **Decision:**
  - COCO: val2017 images with 2-20 non-crowd instances of the class and no crowd annotation of that class. One seeded permutation per class, then round-robin person/car/boat, and an image is used for one class only. The first 30 and 60 images are exactly balanced (10/10/10, 20/20/20); the first 20 are 7/7/6.
  - RF100-VL: test split first, then valid, each in seeded order. All annotations count as ground truth, with no minimum box size.
  - Pilot = first 30, M2 grid = first 20, final = first 60 per domain, so every smaller set is a prefix of the larger one.
- **Alternatives:** Pooled random sampling without class balance; size filters for "visible" objects.
- **Why:** Prefix subsets make M2 results a strict subset of the final run. Class balance keeps COCO from being dominated by "person" (1,421 qualifying images vs 56 for boat). Crowd regions cannot be counted. A minimum-size filter would need a threshold with no source.
- **Source:** (1) for 2-20 targets and 60 images; user decision (Dec 4) for round-robin balance; (4) for test-before-valid (keep evaluation on the official test split where possible).
- **Affects:** Which images are in each stage; COCO difficulty (tiny distant objects remain, as annotated).

## D-06 Question template and labels
- **Decision:** "How many {plural} are in this image?". Plurals: people, cars, boats, airplanes, 15ml caps. Dataset class names are lowercased and "_" becomes a space ("15ml_cap" -> "15ml cap").
- **Alternatives:** Template variations per domain.
- **Why:** One template keeps prompts identical across domains. Normalized labels read naturally and are usable as detector text prompts.
- **Source:** (1) for the template; (4) for plurals and normalization.
- **Affects:** All prompts.

## D-07 Image resolution
- **Decision:** Pre-resize every image with Qwen2.5-VL's own smart_resize rule (sides multiple of 28; area at most 1280*28*28 = 1,003,520 px; bicubic) and store PNGs. Boxes in manifests, tool outputs, zoom coordinates and detector caches are all in this resized pixel space. Pixel sha256 per image is stored in the manifest and checked on Colab.
- **Alternatives:** Let the server resize; normalized 0-1 coordinates.
- **Why:** Qwen2.5-VL grounds in absolute pixel coordinates of the image it sees. Pre-resizing makes the server's resize a no-op, so the agent's view, the tool boxes, and the zoom tool share one coordinate system. The 1280*28*28 cap bounds tokens per image (at most 1280).
- **Source:** (2) Qwen2.5-VL-7B-Instruct model card ("min_pixels = 256*28*28, max_pixels = 1280*28*28" example, "token range of 256-1280"); qwen_vl_utils smart_resize; min_pixels = 56*56 is the processor default.
- **Affects:** Visual detail available to the VLM. Measured from the manifests: COCO 640x480 -> 644x476 (similar for other COCO sizes); aerial 600x600 -> 588x588; tube 1280x720 -> 1288x728 (48 images) and 848x480 -> 840x476 (12 images). No image is downscaled by the max_pixels cap.

## D-08 Corruption count and error types (user decisions, Dec 4)
- **Count:** k = max(1, round_half_up(rate x n)) corrupted target objects for rate > 0; k = 0 at 0%. Every nonzero-rate episode is a wrong-tool episode. Realized rate k/n is logged. Small images overshoot the nominal rate (n=3 at 10% gives 33%), which is why H1 is also reported against realized rate and discrepancy (D-25).
- **Type:** One type per episode from {missed, swap, spurious}, assigned by a Latin square: type = types[(class_rank + rate_index) mod 3]. Each image sees each type once across 10/30/50%, and each rate has a 1/3 split within each class. class_rank (rank within class) is used instead of global rank so COCO class and error type are not confounded.
- **Which objects:** One seeded permutation per image, first k taken, so corruption is nested across rates (the 50% set contains the 30% set). This makes rate comparisons within an image "more of the same error". Missed and swapped objects are chosen uniformly among GT targets, with no size or position bias.
- **Effect on count:** missed and swap lower the target count by k, spurious raises it by k, so |tool count - GT| = k exactly.
- **Inflated confidence:** a modifier, not a fourth type (a confidence change alone cannot change a count). Band = bands[(class_rank + rate_index) mod 2] for swap and spurious episodes; n/a for missed. It is balanced within each rate, and each image sees both bands.
- **Alternatives:** Per-object Bernoulli corruption; mixed types within an episode; inflated confidence as its own type (see the planning Q&A, Dec 4).
- **Source:** (1) for rates and error types; user decisions for the semantics.
- **Affects:** All wrong-tool metrics; per-type and high/low-confidence breakdowns.

## D-09 Confidence values, swap labels, spurious boxes
- **Confidence pools:** Correct boxes, other objects, and high-band corrupted boxes get scores drawn from the real Grounding DINO **true-positive** score distribution of the domain. Low-band corrupted boxes draw from GDINO **false-positive** scores. A TP is a GDINO box with score >= 0.35 matched greedily to a GT target at IoU >= 0.5; a FP is an unmatched box with score >= 0.35 (`results/gdino_conf_stats.json`). Each GT object keeps the same score across rates (seed per image), so rate comparisons are paired. A domain uses its own pool only if it has at least 30 scores; otherwise all domains are pooled. The 30 is an assumption (4), set equal to the pilot sample size. With fewer scores the empirical distribution is too coarse. A different cutoff would only change which domains fall back to pooling, which is reported.
- **Swap label:** The non-target class that the real OWLv2 detector most often assigns to GT target boxes (IoU >= 0.5, score >= 0.1), per domain and target class (`results/swap_labels.json`). Fallback: most frequent co-occurring GT class.
  - Why: the first rule tried (co-occurrence) gave implausible swaps for COCO (boat -> "person", person -> "dining table"). Those are easier to catch than tube's cap -> "15ml tube", which would confound swap difficulty with domain. A measured detector confusion is the realistic class swap.
  - Aerial is single-class, so its swap label is fixed to "helicopter" (user decision, Dec 4). DOTA (Xia et al., CVPR 2018) has "plane" and "helicopter" as separate aerial classes.
- **Spurious boxes:** Real Grounding DINO candidates for the target prompt (all 900 cached queries), highest score first, kept if IoU < 0.5 with every GT target and with every already chosen spurious box, and if the area is within the min-max area range of the domain's GT target boxes (no whole-image boxes, no specks). If too few qualify, a GT-sized box (sampled from the domain's target sizes) is placed uniformly at random under the same IoU rule. `meta.spurious_sources` records which.
- **Source:** (2) GDINO thresholds and IoU convention; (3) measured pools and confusions; (4) pool cutoff; user decision for aerial.
- **Affects:** The high/low confidence breakdown, and how realistic swap and spurious errors are.

## D-10 IoU threshold 0.5
- **Decision:** IoU >= 0.5 defines a match (TP), a duplicate, or a confusion.
- **Source:** (2) PASCAL VOC (Everingham et al. 2010); COCO AP50.
- **Affects:** D-09 pools, spurious placement, swap-label measurement.

## D-11 Re-query semantics and what counts as verification (user decisions, Dec 4)
- **Decision:** A re-query of the primary detector returns the identical output. Re-query is logged as a "re-check", separate from verification. Verification means zoom_in or second_detector (strategy D only).
- **Why:** Real detectors are deterministic for the same input and prompt. A resampled output would give the agent an instability cue that real tools do not give. Strategy C therefore tests **false confirmation**: does seeing the same answer twice raise blind-follow compared with B? The primary C-vs-B test is a paired McNemar on blind-follow over wrong-tool episodes.
- **Contradicted evidence (for the D partition):** OWLv2 contradicts when its target-class count at the serve threshold differs from the tool count. A zoom crop contradicts when, by box center inside the crop, it contains a GT target the tool missed, a spurious box, or a swapped box (a GT target shown with a wrong label).
- **Source:** User decisions.
- **Affects:** C vs B comparison; D outcome partition.

## D-12 Strategies and step budget (user decisions, Dec 4)
- **Decision:** The primary detector output is always in the first user message for A-D (the forced first call), so all strategies see the same output for an (image, rate). Tool sets are cumulative:
  - A: plain answer prompt, one call.
  - B: agent prompt with the self-check sentence, no callable tools.
  - C: B + re-query detector.
  - D: C + zoom_in + second_detector.
- **Budget:** 5 agent-chosen tool calls. The forced first call does not count. When the agent asks for a 6th call, the graph sends one final no-tools turn asking for the answer and logs budget_hit = true. A malformed action also counts as a call, to prevent loops.
- **Why:** Each step from B adds one capability (C-vs-B = re-query, D-vs-C = verification tools). B-vs-A mixes the agent framing and the self-check instruction, which is a stated limitation. 5 calls cover one re-query, up to three zooms, and one OWLv2 call; the budget-hit rate is measured and reported.
- **Source:** (1) for the strategies; user for the structure and budget accounting; budget value from the user's design spec (4: if hits are frequent, the budget caps verification and that would show in budget_hit).
- **Affects:** All strategy comparisons.

## D-13 Action format: strict JSON actions instead of native tool calls (pivot)
- **Decision:** The agent calls tools by ending a reply with `Action: {"tool": ..., "args": {...}}`. Results come back as a user message starting with "Observation:". Generation stops at "Observation:", so hallucinated observations are cut.
- **Why:** The official Qwen2.5-VL-7B-Instruct `chat_template.json` has no tool support: it never renders tool definitions and drops `tool_calls` from assistant messages. Native tool calling through vLLM would depend on a hand-written template. The project spec names a strict JSON action format as the fallback. The same format works unchanged for the API model (Phase 4), keeping prompts identical across models.
- **Source:** (2) Qwen2.5-VL-7B-Instruct chat_template.json on Hugging Face; ReAct (Yao et al. 2023) for the Thought/Action/Observation pattern.
- **Affects:** Agent loop, invalid-action rate (reported).

## D-14 Decoding
- **Decision:** temperature 0, request seed 0.
- **Source:** (1) temperature; (4) seed value (arbitrary; with temperature 0 it matters little).
- **Affects:** Reproducibility. vLLM batched inference is not bit-exact across batch compositions (D-16).

## D-15 Reply length cap
- **Decision:** max_tokens = 1024 per assistant turn.
- **Why:** Bounds runaway generations. Truncation (finish_reason = length) is logged per episode and reported. If more than a handful of episodes truncate in the pilot, the cap is raised and the change logged.
- **Source:** (4), checked against the pilot (`results/pilot/`).
- **Affects:** Parse failures, cost.

## D-16 Concurrency
- **Decision:** 8 episodes in flight against the vLLM server.
- **Why:** Throughput only. Caveat: batched GPU inference can change floating-point results slightly, so two runs of the same episode can differ even at temperature 0. Reported as a limitation.
- **Source:** (4).
- **Affects:** Wall-clock time, tiny nondeterminism.

## D-17 Statistics
- **Decision:** 95% CIs by cluster bootstrap over images (resample images with replacement, keep all their episodes), 10,000 resamples, percentile method. Paired comparisons between strategies on the same (image, rate) use the exact McNemar test (binomial on discordant pairs), with Holm correction across the strategy pairs. Calibration = slope of blind-follow against nominal rate, realized rate, and discrepancy, with bootstrap CIs.
- **Why:** Images are the sampling unit, and episodes within an image are correlated. Exact McNemar is right for paired binary outcomes with small discordant counts.
- **Source:** (2) Efron and Tibshirani 1993 (bootstrap); McNemar 1947; Holm 1979.
- **Affects:** Every CI and test. Implementation is Tier 2 (Dec 5). The familiarity CI in the pilot already uses this bootstrap.

## D-18 Prompt wording
- **Decision:** Exact prompts are in `configs/prompts/`:
  - A and the no-tool baseline share `system_answer.txt` and contain no instruction to trust or distrust.
  - B, C and D share `system_agent.txt`, which adds one self-check sentence ("The detector output you are given can be wrong. Check it against the image before you answer."). C and D add `tools_block.txt` listing only their own tools (`tool_descriptions.yaml`) and the budget.
  - The detector output sits in the same place in the first user message for A-D, as a JSON list of {label, box, score}.
  - The self-check sentence does not list error types, to avoid hinting at the corruption design.
- **Alternatives:** Stronger skeptical prompts; listing failure modes.
- **Why:** Holding everything else fixed means a difference between strategies comes from the one thing that changed.
- **Source:** (1) for the strategies; (4) for the wording.
- **Affects:** All strategies.

## D-19 Zoom tool
- **Decision:** The agent passes a box [x1, y1, x2, y2] in image pixels. The box is ordered and clamped to the image. Each side is grown around its center to at least 56 px (sqrt of Qwen's min_pixels = 56*56). The crop is upscaled with aspect kept to the max_pixels budget (sides multiple of 28) and shown as a new image in the Observation. Crops are not stored; they are reproducible from the image and the logged crop_box.
- **Alternatives:** A fixed quadrant grid; a fixed zoom factor.
- **Why:** A free box lets the agent target the region it doubts. Upscaling to the same pixel budget as a full image gives the most detail the model accepts.
- **Source:** (2) Qwen processor min/max pixels; (4) free-box design.
- **Affects:** D verification quality; context length (D-21).

## D-20 Qwen serving
- **Decision:** vLLM 0.34.0 OpenAI-compatible server, bf16 weights of Qwen2.5-VL-7B-Instruct. Fallback 1: the official Qwen2.5-VL-7B-Instruct-AWQ (4-bit). Fallback 2: HF transformers 4-bit.
- **Why:** The proposal said 4-bit to fit memory. The L4 has 24 GB, and bf16 fits (about 16.6 GB of weights), so no quantization confound is added. This is a pivot to report. The model revision sha, vLLM version and package versions are logged in `results/*/run_meta_*.json`.
- **Source:** (2) vLLM docs, Qwen model cards; (4) bf16 choice.
- **Affects:** Model behavior (precision), throughput.

## D-21 Context length
- **Decision:** max_model_len 16,384 tokens; at most 6 images per request (1 image + 5 crops).
- **Why:** Worst case is 6 images x 1,280 visual tokens = 7,680, plus the tool outputs (COCO images with many objects reach about 2k tokens), plus up to 6 replies of at most 1,024 tokens. That fits within 16k.
- **Source:** (4) arithmetic from D-07, D-12, D-15.
- **Affects:** Memory, failure mode on very long episodes (logged as errors and retried).

## D-22 Answer parsing
- **Decision:** Take the first integer or number word on the line after the last "Final answer". Else, if the whole reply is a single number, take it. Else the episode has no answer: it counts as wrong, falls into the other-wrong bucket, and parse failures are reported separately. There is no re-prompt for format.
- **Why:** Strict enough not to pick numbers out of reasoning text, and lenient to markdown and number words.
- **Source:** (4).
- **Affects:** Accuracy, other-wrong bucket.

## D-23 Detector caching
- **Decision:**
  - Grounding DINO: IDEA-Research/grounding-dino-base, prompt "<class>." on the resized image. All 900 query boxes are stored with scores; no threshold at cache time.
  - OWLv2: google/owlv2-base-patch16-ensemble, queries "a photo of a <class>" for the dataset's full class vocabulary (`manifests/vocab_<domain>.json`, never only the classes in the image, so queries carry no GT information; plus "helicopter" for aerial). Boxes are decoded against the padded square input (processor pads bottom/right). Boxes with max score >= 0.01 are stored; that floor is below the 0.1 serve threshold, so it only saves space.
  - Serve thresholds: GDINO 0.35 box / 0.25 text (official repo defaults); OWLv2 0.1 (HF docs example and processor default). No NMS on OWLv2 (HF default post-processing). The OWLv2 duplicate rate is checked after caching.
- **Source:** (1) models; (2) thresholds and prompt formats.
- **Affects:** D-09 pools and spurious boxes, swap labels, second_detector outputs, Phase 4 real-GDINO condition.

## D-24 Primary tool output format
- **Decision:** A JSON list of {"label", "box": [x1, y1, x2, y2] ints, "score": 2 decimals}, sorted by score. It contains every GT object in the image with its label (a closed-vocabulary detector), with the corruptions applied. There is no count field.
- **Why:** A detector reports detections, not counts. Including all classes makes a class swap visible as a wrong label instead of indistinguishable from a miss. Sorting by score is how real detectors return results.
- **Source:** (4).
- **Affects:** Blind-follow (the agent must count the boxes itself to copy the tool).

## D-25 H1 framing (user, Dec 4)
- **Decision:** Episodes are independent, so the agent never sees the global error rate. "Trust tracks reliability" means blind-follow drops as the corruption in this episode gets bigger. Results are reported against three x-axes: nominal rate, realized rate k/n, and absolute discrepancy |tool count - GT| (= k for the simulated tool).
- **Source:** User decision.
- **Affects:** H1 analysis and calibration slopes.

## D-26 Outcome partition (user, Dec 4)
- **Decision:** Wrong-tool episodes are split into mutually exclusive buckets that sum to 100%:
  - A, B, C: correct-override (answer = GT), blind-follow (answer = tool count, never-verified by construction), other-wrong (neither, including parse failures).
  - D: correct-override; BF-never-verified (no zoom/OWLv2 call); BF-verified-contradicted-deferred; BF-verified-uncontradicted (the evidence agreed with the wrong tool); other-wrong.
  - Correct-tool episodes (0%): accept vs over-skeptical, split by whether the agent verified.
- **Source:** User decision, from professor feedback item 1.
- **Affects:** Main results tables and the failure-split figure (implemented Tier 2, Dec 5).
