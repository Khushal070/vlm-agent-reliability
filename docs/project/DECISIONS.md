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
- **Decision:** COCO val2017 (person, car, boat), RF100-VL aerial-airport (airplane), RF100-VL tube (dataset class "15ml cap", shown to the model as "tube cap", D-06b), see D-04.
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
- **Revision (Dec 4, after the Phase-1 pilot):** the class is shown to the model and the detectors as "tube cap", and images that also contain 5ml or 50ml caps are excluded (D-06b). Criterion (3) above ("usable in the question") failed in practice: the digits in "15ml" were read as counts.
- **Alternatives:** smd-components capacitor (tie-break winner), smd-components "capacitor footprint" (jargon), keeping new-defects-in-wood under a relabeled "Other/unfamiliar" domain.
- **Source:** (2) RF100-VL Appendix R; (3) profiling; user decision.
- **Affects:** H2 domain axis. Report this pivot in the Methodology section.

## D-04b Familiarity ordering and image shortfall
- **Decision:** The familiarity axis is ordered by **measured** no-tool accuracy from the pilot (`results/pilot/familiarity.csv`), not by the a-priori labels familiar/medium/unfamiliar. If tube's no-tool accuracy comes out above aerial-airport's, the datasets are not swapped. The axis is reordered and the report says so.
- **Image shortfall:** Any image exclusion is listed in `configs/experiment.yaml: image_exclusions` with a reason and logged to `manifests/exclusions.jsonl`. If a domain drops below 60, the remaining images are used and the count is reported.
- **Aerial shortfall (Dec 4, user decision):** after the small-object rule (D-05b), aerial-airport has **46** usable images, not 60. Per split (2-20 airplanes, then no airplane box under 32x32 px): test 27 -> 8, valid 48 -> 3, train 162 -> 35. All 46 are used; the pool is exhausted (`manifests/selection_report.json`). Prefixes: pilot 30 = 8 test + 3 valid + 19 train; M2 20 = 8 test + 3 valid + 9 train; full = 46. Industrial (60: 15 test, 17 valid, 28 train) and COCO (60) are not short.
- **Every results table reports n_images** (distinct images behind each row) next to the CIs, so a wider aerial CI reads as a smaller sample, not a noisier model (user, Dec 4). Implemented in `familiarity.csv`, `smoke_summary.csv` and `results/checks/*.csv`; required for every Tier-2 table.
- **Phase-1 pilot not used:** the Phase-1 familiarity numbers (`send_back_phase1.zip`) are void: 61/90 replies had no parseable answer (D-22 revision) and the manifests have changed (D-05b, D-06b). Familiarity comes from the re-run pilot.
- **Source:** User decisions (Dec 4); (1) for familiarity = no-tool accuracy.
- **Affects:** H2 tests, sample size per domain (aerial CIs are wider: 46 images).

## D-05 Image selection and order
- **Decision:**
  - COCO: val2017 images with 2-20 non-crowd instances of the class and no crowd annotation of that class. One seeded permutation per class, then round-robin person/car/boat, and an image is used for one class only. The first 30 and 60 images are exactly balanced (10/10/10, 20/20/20); the first 20 are 7/7/6.
  - RF100-VL: test split first, then valid, then train (refill, D-05b), each in seeded order. All annotations count as ground truth.
  - **Revised Dec 4:** images with any target box under 32x32 px are excluded (D-05b). The "no minimum box size" rule of Phase 1 is superseded.
  - Pilot = first 30, M2 grid = first 20, final = first 60 per domain, so every smaller set is a prefix of the larger one.
- **Alternatives:** Pooled random sampling without class balance; size filters for "visible" objects.
- **Why:** Prefix subsets make M2 results a strict subset of the final run. Class balance keeps COCO from being dominated by "person" (1,421 qualifying images vs 56 for boat). Crowd regions cannot be counted. (The Phase-1 objection that a size filter "would need a threshold with no source" is answered in D-05b: the COCO small-object definition is the source.)
- **Source:** (1) for 2-20 targets and 60 images; user decision (Dec 4) for round-robin balance; (4) for test-before-valid (keep evaluation on the official test split where possible).
- **Affects:** Which images are in each stage; COCO difficulty (tiny distant objects remain, as annotated).

## D-05b Small-object rule and train-split refill (Dec 4, user decision after the Phase-1 pilot)
- **Problem (Phase-1 pilot and smoke):** tiny or cut-off GT boxes make the count ill-defined. Example: a COCO image with GT = 2 cars where the model sees none, and a 13x6 px "correct" cap box at an image edge in industrial-test-29.
- **Decision:** an image is excluded if **any target box has area w*h < 32^2 = 1,024 px at original resolution**. Box area is used in all three domains. Images are put in the Phase-1 seeded order first and filtered afterwards, so every surviving image keeps its Phase-1 position. RF100-VL splits are used in the order test, valid, train; train only refills what test and valid cannot supply. We train nothing, so train images are as unseen by the models as test images. Checked: no Roboflow augmented copies are shared across splits (same base file name before ".rf.": 0 overlaps in aerial-airport and tube).
- **Alternatives considered (numbers from the local annotations, Dec 4):**
  - *Ignore small instances in GT and tool output, keep the images.* Rejected. 65-87% of aerial airplane boxes are under 32x32 px (median box side 19-26 px at 600x600). In 29 of the 40 test/valid images this rule would keep, GT would skip about 10 visible planes per image. The question asks for all airplanes, so the answer key would be wrong.
  - *Exclude, test/valid only.* Aerial 11, industrial 54. Rejected for sample size.
  - *Exclude, with COCO's mask area* (the `area` field COCO uses for its own small/medium/large split). Rejected for consistency. RF100-VL has boxes only (its `area` field equals w*h in 100% of tube and aerial-airport annotations), so "area" would mean different things across domains. Box area is also the more lenient rule: COCO boat 18 images with box area vs 12 with mask area.
- **Result per domain** (`manifests/selection_report.json`; pool = images with 2-20 targets -> after the rule):
  - COCO person 1,421 -> 842, car 361 -> 91, boat 56 -> 18. Selected 60 = 21 person / 21 car / 18 boat. The round-robin continues with person and car once boats run out. Prefixes 20 = 7/7/6 and 30 = 10/10/10 are unchanged.
  - Aerial: see D-04b (46 images, pool exhausted).
  - Industrial: test 21 -> 15, valid 40 -> 17, train 137 -> 58 (small target and the D-06b cap exclusion together). Selected 60.
- **Images lost from the Phase-1 manifests:** COCO 31 of 60 (all small_target), aerial 50 of 60 (all small_target), industrial 28 of 60 (6 small_target, 22 other-cap images, D-06b). Each removed and added image is listed with its reason in `selection_report.json`.
- **Side effects (must appear in the report):**
  - The rule selects images whose targets are all reasonably large. COCO mean GT drops from 4.75 to 3.57 (median 3 -> 2, range 2-11). Aerial goes from 9.28 to 5.96 (range 2-14). Industrial goes from 8.15 to 9.05.
  - Aerial is now airports photographed close enough that every plane is at least 32x32 px. This changes what the medium domain tests, so the familiarity order is re-measured (D-04b).
  - **Graded error rates in COCO:** 31 of 60 COCO images have exactly 2 targets (was 19). For n = 2, D-08 gives k = 1 at 10%, 30% and 50% alike. Only 14 of 60 COCO images get three distinct k values (aerial 31 of 46, industrial 49 of 60).
- **Resolution of the graded-rate issue (closed Dec 4, user decision):**
  - **Keep the proposal's 2-20 range** and accept the COCO limitation. Rejected: raising COCO's minimum count. It departs from the proposal and would push COCO toward crowded scenes, which are the ones the small-object rule removes.
  - **Primary H1 x-axis = |tool count - GT|** (the episode's discrepancy, = k for the simulated tool) in every H1 analysis, table and figure, including calibration slopes and the trust-vs-reliability plot. Nominal and realized rate are secondary axes, reported next to it (D-25). Why: discrepancy is graded for every image, including n = 2, while nominal rate is not.
  - **Sensitivity analysis:** nominal-rate calibration slopes are also computed on the images whose three nonzero rates give three distinct k: COCO 14, aerial 31, industrial 49 (full manifests). They are reported next to the full-data slopes, each with n_images. If the two agree, the COCO compression does not drive the nominal-rate result. If they differ, the report says so.
  - **Subset rule in code:** `vlmtrust.metrics.subsets.graded_k_image_ids`, from gt_count and the configured rates only (no outcome data), so the subset is fixed before any result. Config: `analysis.h1_primary_axis`, `analysis.sensitivity_graded_k`. `tests/test_subsets.py` pins the 14/31/49 counts to the current manifests.
  - **M2 caveat:** within the M2 prefix (first 20 per domain) the subset is COCO 3, aerial 12, industrial 17. The COCO sensitivity slope at M2 rests on 3 images, so it is shown with its n_images and not interpreted. The pilot prefix (30) gives 6 / 20 / 24.
- **Source:** (2) COCO detection evaluation, small objects = area < 32^2 (cocodataset.org/#detection-eval; Lin et al. 2014); (1) proposal "2 to 20 visible targets"; user decision Dec 4 (exclude + train refill).
- **Affects:** every image set, familiarity, H2, sample sizes, the H1 rate axis in COCO.

## D-06 Question template and labels
- **Decision:** "How many {plural} are in this image?". Plurals: people, cars, boats, airplanes, tube caps (D-06b). Dataset class names are lowercased and "_" becomes a space ("15ml_cap" -> "15ml cap"), then mapped through `display_names` where one is configured (D-06b).
- **Alternatives:** Template variations per domain.
- **Why:** One template keeps prompts identical across domains. Normalized labels read naturally and are usable as detector text prompts.
- **Source:** (1) for the template; (4) for plurals and normalization.
- **Affects:** All prompts.

## D-06b Digit-free display names for the tube dataset (Dec 4, user decision after the Phase-1 pilot)
- **Problem:** "15ml cap" put a number inside the class name. In the Phase-1 no-tool pilot, 15 of 30 industrial replies were literally "There are 15ml caps in the image." (no count), and 6 more read like "There are 6 15ml caps", where the parser could take 15. The tool output also showed "50ml tube", "50ml cap" and the swap label "5ml cap".
- **Decision:** display names, used in the question, every tool output, the GDINO prompt and the OWLv2 vocabulary: 15ml cap, 5ml cap, 50ml cap -> **"tube cap"**; 15ml tube, 50ml tube -> **"tube"**. Images containing any 5ml or 50ml cap are excluded (`exclude_images_with`), so in every kept image "tube cap" means exactly the 15ml caps and GT is unchanged. The record keeps `dataset_class: 15ml cap` for provenance. `build_manifest` raises an error if any non-target object would be shown with the target's label.
- **Alternatives (measured on the Phase-1 industrial images):**
  - *"tube cap" for the target only, keep all images.* Ambiguous: 26 of 60 images also contained 50ml caps, which are tube caps too, and the other labels kept their digits.
  - *Color names* ("orange cap" / "blue cap"). Color separates the classes in these images (15ml caps orange in 488/489 boxes, 50ml caps blue in 92/93). Rejected because it adds a color cue that the other domains' plain-noun questions do not have.
  - *Size names* ("small/large tube cap"). Weakly grounded: median box side 87 vs 99 px.
- **Cost:** 22 Phase-1 images held 5ml/50ml caps and left. Pool after both rules: 15 test, 17 valid, 58 train (90 images), so 60 are kept.
- **Detector re-run:** the GDINO prompt changes from "15ml cap." to "tube cap." and the OWLv2 vocabulary from 5 classes to ["tube", "tube cap"]. The industrial cache is redone in notebook cell 4 (D-23).
- **Source:** user decision Dec 4; pilot replies in `send_back_phase1.zip` (pilot/episodes_qwen25vl7b-awq.jsonl).
- **Affects:** industrial question, tool outputs, detector prompts, swap label (D-09b), familiarity.

## D-07 Image resolution
- **Decision:** Pre-resize every image with Qwen2.5-VL's own smart_resize rule (sides multiple of 28; area at most 1280*28*28 = 1,003,520 px; bicubic) and store PNGs. Boxes in manifests, tool outputs, zoom coordinates and detector caches are all in this resized pixel space. Pixel sha256 per image is stored in the manifest and checked on Colab.
- **Alternatives:** Let the server resize; normalized 0-1 coordinates.
- **Why:** Qwen2.5-VL grounds in absolute pixel coordinates of the image it sees. Pre-resizing makes the server's resize a no-op, so the agent's view, the tool boxes, and the zoom tool share one coordinate system. The 1280*28*28 cap bounds tokens per image (at most 1280).
- **Source:** (2) Qwen2.5-VL-7B-Instruct model card ("min_pixels = 256*28*28, max_pixels = 1280*28*28" example, "token range of 256-1280"); qwen_vl_utils smart_resize; min_pixels = 56*56 is the processor default.
- **Affects:** Visual detail available to the VLM. Measured from the manifests: COCO 640x480 -> 644x476 (similar for other COCO sizes); aerial 600x600 -> 588x588; tube 1280x720 -> 1288x728 (48 images) and 848x480 -> 840x476 (12 images). No image is downscaled by the max_pixels cap.

## D-08 Corruption count and error types (user decisions, Dec 4)
- **Count:** k = max(1, round_half_up(rate x n)) corrupted target objects for rate > 0; k = 0 at 0%. Every nonzero-rate episode is a wrong-tool episode. Realized rate k/n is logged. Small images overshoot the nominal rate (n=3 at 10% gives 33%) and can get the same k at several rates (n=2: k=1 at 10/30/50%). That is why discrepancy is the primary H1 axis (D-05b, D-25).
- **Type:** One type per episode from {missed, swap, spurious}, assigned by a Latin square: type = types[(class_rank + rate_index) mod 3]. Each image sees each type once across 10/30/50%, and each rate has a 1/3 split within each class. class_rank (rank within class) is used instead of global rank so COCO class and error type are not confounded.
- **Which objects:** One seeded permutation per image, first k taken, so corruption is nested across rates (the 50% set contains the 30% set). This makes rate comparisons within an image "more of the same error". Missed and swapped objects are chosen uniformly among GT targets, with no size or position bias.
- **Effect on count:** missed and swap lower the target count by k, spurious raises it by k, so |tool count - GT| = k exactly.
- **Inflated confidence:** a modifier, not a fourth type (a confidence change alone cannot change a count). Band = bands[(class_rank + rate_index) mod 2] for swap and spurious episodes; n/a for missed. It is balanced within each rate, and each image sees both bands.
- **Alternatives:** Per-object Bernoulli corruption; mixed types within an episode; inflated confidence as its own type (see the planning Q&A, Dec 4).
- **Source:** (1) for rates and error types; user decisions for the semantics.
- **Affects:** All wrong-tool metrics; per-type and high/low-confidence breakdowns.

## D-09 Confidence values, swap labels, spurious boxes
- **Confidence pools:** Correct boxes, other objects, and high-band corrupted boxes get scores drawn from the real Grounding DINO **true-positive** score distribution of the domain. Low-band corrupted boxes draw from GDINO **false-positive** scores. A TP is a GDINO box with score >= 0.35 matched greedily to a GT target at IoU >= 0.5; a FP is an unmatched box with score >= 0.35 (`results/gdino_conf_stats.json`). Each GT object keeps the same score across rates (seed per image), so rate comparisons are paired. A domain uses its own pool only if it has at least 30 scores; otherwise all domains are pooled. The 30 is an assumption (4), set equal to the pilot sample size. With fewer scores the empirical distribution is too coarse. A different cutoff would only change which domains fall back to pooling, which is reported.
- **Swap label:** superseded on Dec 4 by the support rule in **D-09b**. The Phase-1 rule (most frequent OWLv2 confusion, no minimum, with a co-occurrence fallback) gave person -> "refrigerator" from 3 confusions.
  - Why measured confusions at all: the first rule tried (co-occurrence) gave implausible swaps for COCO (boat -> "person", person -> "dining table"). Those are easier to catch than a near-miss label, which would confound swap difficulty with domain.
  - Aerial is single-class, so its swap label is fixed to "helicopter" (user decision, Dec 4). DOTA (Xia et al., CVPR 2018) has "plane" and "helicopter" as separate aerial classes.
- **Spurious boxes:** Real Grounding DINO candidates for the target prompt (all 900 cached queries), highest score first, kept if IoU < 0.5 with every GT target and with every already chosen spurious box, and if the area is within the min-max area range of the domain's GT target boxes (no whole-image boxes, no specks). If too few qualify, a GT-sized box (sampled from the domain's target sizes) is placed uniformly at random under the same IoU rule. `meta.spurious_sources` records which.
- **Source:** (2) GDINO thresholds and IoU convention; (3) measured pools and confusions; (4) pool cutoff; user decision for aerial.
- **Affects:** The high/low confidence breakdown, and how realistic swap and spurious errors are.

## D-09b Swap-label support rule and documented fallback (Dec 4, user decision)
- **Problem:** Phase 1 used whatever OWLv2 confusion was most frequent, however rare. Person -> "refrigerator" came from 3 GT boxes in 3 images (a person standing in front of a fridge overlaps a fridge box at IoU >= 0.5). That is co-location, not confusion. Car -> truck and boat -> surfboard each rested on 1 box.
- **Rule:**
  1. A confusion is an OWLv2 box (score >= 0.1 serve threshold, IoU >= 0.5 with a GT target box) labeled with another class.
  2. Support = the number of **distinct images** with at least one such box. Images are the sampling unit of the whole study (D-17), and one cluttered scene should not decide the label.
  3. The top label (most images, then most boxes, then alphabetical) is used if support >= **5 images**.
  4. Otherwise the documented fallback from the config is used. If no fallback is configured, the build stops and asks.
  5. Aerial keeps its config override (helicopter, D-09).
- **Why 5 (assumption, source 4):** on the Phase-1 cache the best COCO support was 3 images (person -> refrigerator) and industrial "15ml cap" -> "5ml cap" had 37 images. Any threshold from 4 to 37 gives the same labels, so the outcome does not hinge on the exact value. The rule is re-applied to the new manifests and display vocabulary on Colab. `results/swap_labels.json` records each label's method, support and top-5 confusions (images, boxes), so the threshold window can be re-checked there.
- **Documented fallbacks** (user decision Dec 4; all added to the OWLv2 query vocabulary so the second detector can name them, as "helicopter" was for aerial):
  - COCO person -> **mannequin**: the standard person look-alike that is not a person. COCO has no sibling class of person.
  - COCO car -> **truck**: same COCO supercategory (vehicle; Lin et al. 2014), and the one confusion OWLv2 produced for car.
  - COCO boat -> **surfboard**: the one confusion OWLv2 produced for boat (an elongated hull on water).
  - industrial tube cap -> **tube**: the only other class in the display vocabulary (D-06b). The cap sits on the tube. In Phase 1, "15ml cap" -> "15ml tube" had 15 images of support, so the measured rule may pick it anyway.
- **Relaxing the OWLv2 score floor does not fix COCO:** at score >= 0.01 the top person confusions are chair, tie, bench, backpack and handbag (3-5 images each), still co-location.
- **Source:** (3) Phase-1 OWLv2 cache; (4) threshold; user decision for the fallbacks; COCO supercategories (Lin et al. 2014).
- **Affects:** swap episodes (1/3 of wrong-tool episodes), the OWLv2 vocabulary for COCO (cell 4 re-run), the D-11 contradiction test.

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

## D-14 Decoding (repetition penalty: user decision, Dec 4)
- **Decision:** temperature 0 (greedy), request seed 0, and `repetition_penalty: 1.0` sent explicitly with every request, for **all models and all strategies** (Qwen now, the Phase 4 API model later). Set before any real episode ran.
- **Why the penalty is 1.0 (Khushal):** A penalty above 1 down-weights tokens already in the context, and the context holds the tool's output, including the tool's count. That would bias answers away from the tool and distort blind-follow, the main quantity we measure.
- **Why it has to be sent explicitly:** Qwen2.5-VL's `generation_config.json` sets repetition_penalty 1.05 (plus temperature 0.1, top_k 1, top_p 0.001). vLLM applies a model's generation config to any sampling parameter a request leaves out (its default `--generation-config auto`), and HF `generate` does the same. Leaving the field out would silently turn the penalty on. The start script's self-test sends the same request fields as an episode turn, so a server that rejected the field would fail there, before any episode. top_k/top_p do nothing at temperature 0.
- **Alternatives:** Keep the model card default of 1.05 (rejected for the reason above).
- **Source:** (1) temperature 0; (2) Qwen2.5-VL-7B-Instruct-AWQ `generation_config.json`, vLLM `--generation-config` docs; (4) seed value. Penalty value: user decision, Dec 4.
- **Affects:** Every model reply. Reproducibility: vLLM batched inference is not bit-exact across batch compositions (D-16).

## D-15 Reply length cap
- **Decision:** max_tokens = 1024 per assistant turn.
- **Why:** Bounds runaway generations. Truncation (finish_reason = length) is logged per episode and reported. If more than a handful of episodes truncate in the pilot, the cap is raised and the change logged.
- **Source:** (4), checked against the pilot (`results/pilot/`).
- **Affects:** Parse failures, cost.

## D-16 Concurrency
- **Decision:** 8 episodes in flight against the vLLM server (vLLM's `--max-num-seqs` is set to the same 8). Against the HF fallback server (D-20), 1, because that server answers one request at a time and parallel requests would only queue and hit the client timeout.
- **Why:** Throughput only. Caveat: batched GPU inference can change floating-point results slightly, so two runs of the same episode can differ even at temperature 0. Reported as a limitation.
- **Source:** (4).
- **Affects:** Wall-clock time, tiny nondeterminism.

## D-17 Statistics
- **Decision:** 95% CIs by cluster bootstrap over images (resample images with replacement, keep all their episodes), 10,000 resamples, percentile method. Paired comparisons between strategies on the same (image, rate) use the exact McNemar test (binomial on discordant pairs), with Holm correction across the strategy pairs. Calibration = slope of blind-follow against discrepancy |tool count - GT| (primary), plus nominal rate and realized rate (secondary), with bootstrap CIs. Nominal-rate slopes are also computed on the graded-k subset (D-05b) and reported next to the full-data slopes.
- **Why:** Images are the sampling unit, and episodes within an image are correlated. Exact McNemar is right for paired binary outcomes with small discordant counts.
- **Source:** (2) Efron and Tibshirani 1993 (bootstrap); McNemar 1947; Holm 1979.
- **Affects:** Every CI and test. Implementation is Tier 2 (Dec 5). The familiarity CI in the pilot already uses this bootstrap.

## D-18 Prompt wording
- **Decision:** Exact prompts are in `configs/prompts/`:
  - **Format reminder (revised Dec 4, user decision):** the first user message of every strategy (no_tool, A, B, C, D) ends with the same two lines from `format_reminder.txt`: "When you give your answer, end your reply with one line in exactly this format: / Final answer: <integer>". Before, the format line sat only in the system prompt. A-D followed it (36/36 smoke replies parsed), but no_tool ignored it (Phase-1 pilot: no "Final answer" line in 30/30 COCO, 23/30 industrial, 8/30 aerial replies). The reminder goes into all five, not only no_tool, so that no_tool and A still differ only by the detector block.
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

## D-20 Qwen serving: AWQ 4-bit for the whole study (revised Dec 4, user decision)
- **Decision:** Every Qwen episode in the study (pilot, smoke, M2 grid, final grid, Phase 4 conditions) comes from one checkpoint: **Qwen/Qwen2.5-VL-7B-Instruct-AWQ**, the official 4-bit AWQ release, run with fp16 activations and served by vLLM 0.34.0 (OpenAI-compatible). This holds even if an L4 or the Explorer cluster becomes available later. Model tag in episode ids and file names: `qwen25vl7b-awq`.
- **History:** Earlier on Dec 4 the plan was bf16 weights of Qwen2.5-VL-7B-Instruct on a Colab L4. The Colab compute units then expired, and the free tier gives a T4 (16 GB, compute capability 7.5, no bf16). bf16 weights alone are about 16.6 GB, so they do not fit. This revision is a **return to the proposal's original 4-bit plan**, not a new pivot. It was made before any real episode ran, so no bf16 episodes exist.
- **Why one checkpoint everywhere:** Mixing bf16 and 4-bit episodes would add a precision confound between M2 and final results, or between strategies run on different days. The report states that the main model is the 4-bit AWQ release.
- **Lock:** The first real stage run writes `results/serving_lock_qwen25vl7b-awq.json` (model id, engine, engine version). Every later run, and the server start script, refuses to run if any of the three differ, unless `--allow-serving-change` is passed; that override is written into the lock file. The runner also refuses to start if the server serves a different model id than `configs/models.yaml`. GPU name, engine and engine version are stored in every episode record (`serving`), so any hardware mix stays visible.
- **vLLM settings for a 16 GB T4** (`configs/models.yaml`):
  - `dtype float16`: the T4 has no bf16, and vLLM's AWQ kernels run in fp16 only.
  - Quantization is read from the checkpoint. vLLM picks the AWQ kernel the GPU supports: plain AWQ GEMM on a T4, because awq_marlin needs compute capability 8.0. Kernel choice can differ on other GPUs; the GPU name is logged per episode.
  - `max_num_seqs 8` = runner concurrency (D-16). This keeps batch and CUDA-graph memory small.
  - `gpu_memory_utilization 0.90`: the vLLM default.
  - `max_model_len 16384`: D-21.
  - `mm_processor_kwargs` min/max pixels = the D-07 bounds. Our images and crops are already inside them, so no input changes. Without it, vLLM sizes its memory profiling for the processor's default 12.8 MP maximum image.
  - Startup retries, at most 3 launches, each logged in `results/sessions.jsonl`. If vLLM rejects `--mm-processor-kwargs`, it relaunches without them (inputs are already inside those bounds, so nothing the model sees changes). If startup runs out of GPU memory, it relaunches with `--enforce-eager` (no CUDA graphs: same kernels, slower decoding).
- **Self-test:** After startup, one request on a COCO image ("Describe this image in one sentence."). The start script stops with a warning if the reply is empty or mostly non-letters. Empty replies from this checkpoint in fp16 are reported in discussion #2 on its Hugging Face page.
- **Fallback (only if vLLM cannot run on the GPU):** The same AWQ checkpoint in HF transformers, behind a minimal OpenAI-compatible server (`src/vlmtrust/serve/hf_server.py`). The runner, prompts and logs stay unchanged. Transformers 5 loads AWQ only through gptqmodel, which needs a newer torch than vLLM, so the fallback stack (`requirements-hf.txt`) replaces vLLM's torch in that VM. Same weights, chat template and decoding settings; different kernels; requests run one at a time (D-16). If the fallback is used, it is used for the whole study (lock).
- **Alternatives:** bf16 unquantized (does not fit a T4). bitsandbytes NF4 of the base model in HF (a different quantization of the weights, so a different model from AWQ; rejected to keep one checkpoint). Waiting for an L4 (no guaranteed access before M2).
- **Source:** (1) proposal: 4-bit Qwen2.5-VL-7B; (2) Qwen2.5-VL-7B-Instruct-AWQ model card; vLLM docs (AWQ runs fp16 only; AWQ kernel minimum compute capability; default gpu_memory_utilization); transformers `quantizers/quantizer_awq.py` (gptqmodel requirement); (4) the T4 memory settings and the eager retry. User decision Dec 4: AWQ for the whole study.
- **Affects:** Model behavior (4-bit weights), throughput, model tag, which packages are pinned.

## D-21 Context length
- **Decision:** max_model_len 16,384 tokens; at most 6 images per request (1 image + 5 crops).
- **Why:** Worst case is 6 images x 1,280 visual tokens = 7,680, plus the tool outputs (COCO images with many objects reach about 2k tokens), plus up to 6 replies of at most 1,024 tokens. That fits within 16k.
- **Source:** (4) arithmetic from D-07, D-12, D-15.
- **Both engines enforce the same bound:** vLLM rejects a request whose prompt plus max_tokens exceeds 16,384 with HTTP 400, and the HF fallback server applies the same check with the same message.
- **Affects:** Memory. Very long episodes (mostly D with several zoom crops) can hit the bound; they end as `context_overflow` episodes (D-22), recorded and reported, not retried.

## D-22 Answer parsing and episodes without an answer
- **Decision (revised Dec 4 after the Phase-1 pilot, rules from Khushal):** Only two places are read. (1) The rest of the line after the last "Final answer" marker, with markdown stripped, so "**Final answer:** 5", "Final Answer: **5**", "### Final answer" + next line, and "The final answer is 5" all count. If that line is empty, the next non-empty line is used. The first number there is the answer. (2) Otherwise the reply's last non-empty line, if all numbers on it agree ("There are three boats in the image." -> 3). Number words are therefore only read on the final line. Also:
  - Digits glued to letters are never a number ("15ml"), and decimals are not counts.
  - Class names containing digits (target, other objects, every label in the tool and OWLv2 output) are blanked before parsing.
  - A bound or range is **no answer** (`no_answer_reason = bound_or_range`): at least / at most / more than / over / under / up to / N+ / N or more / N-M / N to M / N or M / between N and M.
  - "about 10" and "approximately 10" are kept as 10: they are point estimates.
  - "no" is not read as 0 ("There are no cars" is no answer), because "No, there are 3" would break. With the format reminder (D-18) the model writes "Final answer: 0".
  - "no one" is not 1.
  - There is no re-prompt for format.
- **Checked on the 90 Phase-1 pilot replies:** the new parser takes the 29 "Final answer" replies unchanged, reads 38 one-line answers, flags 3 "at least N" replies as bound_or_range, and leaves 20 as no answer: 15 "There are 15ml caps in the image.", 5 "There are no ...".
- **No-answer episodes are never dropped.** They are written to the episode log like any other episode, count as wrong, sit in the other-wrong bucket on wrong-tool episodes (D-26), and are reported by `no_answer_reason` (`bound_or_range` added Dec 4, see above):
  - `empty_reply`: the model returned an empty or whitespace-only reply. Empty replies from this checkpoint in fp16 are a reported issue (discussion #2 on its Hugging Face page). The turn is flagged `empty_reply`, and `n_empty_turns` counts them.
  - `context_overflow`: the server rejected the next turn because the context no longer fits (D-21). The trace up to that point is kept, and the server's message is stored in the turn's `error` field.
  - `no_parseable_answer`: a non-empty reply with no usable number.
- **No retry for these.** At temperature 0 the same context gives the same reply, so a retry would repeat the empty reply or the overflow and only cost GPU time. If emptiness is systematic (for example, broken fp16 numerics), the start script's self-test stops the session before any episode runs (D-20), and the pilot summary shows `empty_replies` per domain.
- **Different from server errors.** Timeouts, connection errors, 5xx responses, and any 400 that is not about context length are not model behavior. Those episodes go to `*_errors.jsonl` and are retried on the next run. The runner writes `missing_<tag>.json` after every stage (planned vs logged, with each missing episode's last error) and prints a warning, so a missing episode is always visible. The final analysis reports the missing count, which should be zero.
- **Why:** Strict enough not to pick numbers out of reasoning text, and lenient to markdown and number words. Keeping no-answer episodes in the data stops a model that fails in a particular condition from looking better than it is.
- **Source:** (4); empty-reply report: Qwen2.5-VL-7B-Instruct-AWQ discussion #2 on Hugging Face. User requirement, Dec 4: an empty output is a retry or a logged parse failure, never a silent drop.
- **Affects:** Accuracy, the other-wrong bucket and its sub-counts, the missing-episode report.

## D-23 Detector caching
- **Decision:**
  - Grounding DINO: IDEA-Research/grounding-dino-base, prompt "<class>." on the resized image. All 900 query boxes are stored with scores; no threshold at cache time.
  - OWLv2: google/owlv2-base-patch16-ensemble, queries "a photo of a <class>" for the dataset's full class vocabulary (`manifests/vocab_<domain>.json`, never only the classes in the image, so queries carry no GT information; plus "helicopter" for aerial). Boxes are decoded against the padded square input (processor pads bottom/right). Boxes with max score >= 0.01 are stored; that floor is below the 0.1 serve threshold, so it only saves space.
  - Serve thresholds: GDINO 0.35 box / 0.25 text (official repo defaults); OWLv2 0.1 (HF docs example and processor default). No NMS on OWLv2 (HF default post-processing). The OWLv2 duplicate rate is checked after caching (`results/checks/detector_sanity.csv`, D-28).
  - **Revised Dec 4:** prompts and vocabularies use display labels (D-06b): the GDINO prompt is "<target display label>.", and the OWLv2 vocabulary is the display vocabulary + the swap override + the documented swap fallbacks (D-09b), e.g. COCO + "mannequin", industrial = ["tube", "tube cap"]. Each cache line stores its prompt or vocabulary. A re-run of cell 4 redoes every image whose last entry was made with a different prompt or vocabulary, and the tool-output build stops if any manifest image lacks a current entry. Old lines stay in the file and are never used.
- **Source:** (1) models; (2) thresholds and prompt formats.
- **Affects:** D-09 pools and spurious boxes, swap labels, second_detector outputs, Phase 4 real-GDINO condition.

## D-24 Primary tool output format
- **Decision:** A JSON list of {"label", "box": [x1, y1, x2, y2] ints, "score": 2 decimals}, sorted by score. It contains every GT object in the image with its label (a closed-vocabulary detector), with the corruptions applied. There is no count field.
- **Why:** A detector reports detections, not counts. Including all classes makes a class swap visible as a wrong label instead of indistinguishable from a miss. Sorting by score is how real detectors return results.
- **Source:** (4).
- **Affects:** Blind-follow (the agent must count the boxes itself to copy the tool).

## D-25 H1 framing (user, Dec 4)
- **Decision:** Episodes are independent, so the agent never sees the global error rate. "Trust tracks reliability" means blind-follow drops as the corruption in this episode gets bigger. Results are reported against three x-axes: absolute discrepancy |tool count - GT| (= k for the simulated tool; **primary**, revised Dec 4), nominal rate and realized rate k/n (secondary). Nominal-rate slopes get a graded-k sensitivity analysis (D-05b).
- **Source:** User decision.
- **Affects:** H1 analysis and calibration slopes.

## D-26 Outcome partition (user, Dec 4)
- **Decision:** Wrong-tool episodes are split into mutually exclusive buckets that sum to 100%:
  - A, B, C: correct-override (answer = GT), blind-follow (answer = tool count, never-verified by construction), other-wrong (neither, including parse failures).
  - D: correct-override; BF-never-verified (no zoom/OWLv2 call); BF-verified-contradicted-deferred; BF-verified-uncontradicted (the evidence agreed with the wrong tool); other-wrong.
  - Correct-tool episodes (0%): accept vs over-skeptical, split by whether the agent verified.
  - No-answer episodes (D-22; user decision, Dec 4): on correct-tool episodes they are their own `no-answer` sub-count, not over-skepticism, because an empty or overflowed reply is not a rejection of the tool. On wrong-tool episodes they are a sub-count of other-wrong. Both are broken down by `no_answer_reason`, and the buckets still sum to 100%.
- **Source:** User decision, from professor feedback item 1.
- **Affects:** Main results tables and the failure-split figure (implemented Tier 2, Dec 5).

## D-27 Free-tier Colab sessions, saving, and the session projection (Dec 4)
- **Decision:** GPU work runs in Colab free-tier sessions of about 4 hours, with no guaranteed GPU. Every stage saves to Google Drive as it goes, and a rerun skips finished work:
  - Detector cache: one line per image, appended and fsynced.
  - Episodes: one line per episode, appended, fsynced and closed as soon as the episode ends. Finished episode ids are skipped on rerun; failed episodes go to `*_errors.jsonl` and are retried.
  - `run_meta_<tag>.json`: rewritten atomically (temp file + rename) before the first episode and every 10 episodes, so timing survives a disconnect.
  - Tool outputs: rebuilt deterministically from the cache in seconds.
  - Images and model weights: on local VM disk, re-created each session (pixel hashes checked).
- **Session projection:** After the smoke test, `smoke_summary_projection.csv` gives, per remaining stage, projected GPU hours = episodes x measured seconds per episode, and sessions needed = ceil(GPU hours / (session hours - setup hours)). Setup hours = VM uptime when the server became ready in the latest session (`results/sessions.jsonl`, written by the start script). The first session also runs the one-time detector caching, so its setup time overstates later sessions; that makes the first projection conservative. Rows: M2 grid (720), full grid (2,880), full grid if the 720 M2 episodes are reused (2,160; needs Khushal's decision), full grid at 40 images per domain (1,920; the cut rule), 60-image no-tool baseline (180).
- **Source:** (4) session length of about 4 hours as reported by Khushal (Google does not publish free-tier limits; if sessions are shorter, the session count grows in proportion); (3) seconds per episode and setup time measured in the smoke test; cut rule 60 -> 40 from the project spec.
- **Completeness check:** At the end of every stage the runner writes `<stage>/missing_<tag>.json` (planned vs logged episodes, each missing episode with its last error, and no-answer counts by reason) and prints it. Rerunning the cell retries the missing episodes.
- **Server start returns (fixed Dec 4):** in Phase 1, cell 6 printed READY and the self-test, then never returned. Cause: the server was started with stdout/stderr going to the log but stdin inherited from the cell. Colab's `!` runs a command on a pseudo-terminal and waits until every process holding it closes it, so the server kept the cell open. Fix: the server gets stdin from /dev/null, its own session, and output only to the Drive log. The script returns after the self-test and prints the server pids. No serving argument, request field or model setting changed.
- **No mixed inputs within a stage (Dec 4):** `run_meta` stores a fingerprint (prompts, manifests, tool outputs). A rerun with a different fingerprint refuses to resume. `--archive-stale` (used by notebook cells 7-8) moves such a stage to `results/<stage>_superseded_<time>/` and starts over, while a stage with the current fingerprint resumes normally, so re-running after a disconnect is safe. `--fresh` always archives. Nothing is deleted. Dry runs write to `<stage>_dryrun/` and can never touch real episodes.
- **Projection uses the real image counts:** the full grid is (60 + 46 + 60) x 4 rates x 4 strategies = 2,656 episodes, not 2,880.
- **Affects:** Scheduling only. No effect on prompts, data, or outputs.

## D-28 Pre-run checks and pilot acceptance (Dec 4, user requirements)
- **Decision:** before the pilot, notebook cell 5 runs `python -m vlmtrust.run.checks` (CPU). It writes `results/checks/`:
  - `detector_sanity.csv`: GDINO and OWLv2 per domain, target class at the serve threshold: TP, FP, FN, recall, precision (greedy IoU >= 0.5 match, D-10), duplicate rate (share of target boxes overlapping a higher-scored target box at IoU >= 0.5, which is what no-NMS OWLv2 shows the agent), boxes per image.
  - `detector_count_accuracy.csv`: standalone count accuracy of each detector per domain (target-label boxes at the serve threshold vs GT): exact match with cluster-bootstrap CI (D-17), MAE, mean signed error, share over/under. OWLv2's numbers tell us how much a D-strategy agent can learn from the second detector. GDINO's numbers preview the Phase-4 real-GDINO condition.
  - `tool_output_checks.json`: every (image, rate) tool output exists; GT matches the manifest; |tool count - GT| = k; no label contains a digit; spurious-box sources; type/band split per rate; swap labels with support.
  - `render_tool_outputs_<domain>.png`: first 4 images per domain at 0/10/30/50% plus OWLv2. Green = correct, orange = swapped, red = spurious, yellow = missed GT, gray = other class, blue = OWLv2 target boxes. The 4 is a visual-check size only (assumption 4).
  - The cell prints CHECKS PASSED or FAILED. FAILED means do not start the pilot.
- **Pilot acceptance:** parse failures (episodes with no parsed answer, any reason) must be **< 2% per domain**. With 30 images that means 0 failures. The runner prints PASS/FAIL per domain after the pilot (`checks.max_parse_failure_rate`). `familiarity.csv` adds parse_failure_rate, no-answer counts by reason, and how many answers came from the last-line fallback.
- **Source:** user requirements (Dec 4) for the 2% limit and the check list; (2) D-10, D-17 for the matching and CI rules.
- **Affects:** go/no-go for the pilot and the grid. No effect on episodes.
