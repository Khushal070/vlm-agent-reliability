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
- **Official pilot (Phase 1b, run Dec 5; `results/pilot/familiarity.csv` in `send_back_phase1b.zip`):** 30 images per domain, no tool, temperature 0, parse failures 0/30 in every domain (acceptance rule D-28 met).

  | domain | n_images | no-tool exact accuracy [95% cluster-bootstrap CI] | MAE | familiarity rank |
  |---|---|---|---|---|
  | coco | 30 | 46.7% [30.0, 63.3] | 0.60 | 1 |
  | aerial | 30 | 33.3% [16.7, 50.0] | 1.73 | 2 |
  | industrial | 30 | 16.7% [3.3, 30.0] | 2.10 | 3 |

  The measured order matches the proposal's a-priori order (COCO familiar, aerial medium, industrial unfamiliar), so no reordering is needed. These are the familiarity numbers for H2 and the reference for the OWLv2 flag in D-29. Re-checked by the Tier-2 report on the same file (`partition_pooled.csv`: 14/30, 10/30, 5/30 correct).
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
  1. A confusion is a box of the **served** OWLv2 output (IoU >= 0.5 with a GT target box) labeled with another class. Revised Dec 5: served = class-wise NMS + the domain's frozen threshold (D-29), the same list the agent sees, so the swap label is measured on the detector as the study uses it. Phase 1b used score >= 0.1 without NMS. `swap_labels.json` stores the threshold and NMS IoU each label was measured with. The labels are re-measured after calibration; with fewer boxes the support can only stay or drop, so the documented fallbacks may replace measured labels, never the reverse.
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
- **Re-measured at the frozen OWLv2 thresholds (Dec 5; `results/checks/tool_output_checks.json`, `configs/frozen_m2.json: settings.swap_labels`):** labels unchanged. COCO best support: boat 2, car 0, person 1 image, so the documented fallbacks surfboard / truck / mannequin stay, as in Phase 1b. Industrial tube cap -> tube by measured confusion, support 13 images (21 at Phase 1b's 0.1 without NMS), still above 5. The rebuilt primary-tool outputs are byte-identical (LF) to the Phase-1b Colab build in all three domains, so the A-C inputs of the pilot and smoke did not change; only D's OWLv2 observation did.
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
- **Contradicted evidence (for the D partition):** OWLv2 contradicts when its target-class count **in exactly the list the agent was shown** differs from the tool count (revised Dec 5, user rule: served = class-wise NMS + frozen threshold, D-29). The count is taken from the same list at the moment of the call and logged in the event (`owl_target_count`, plus `owl_serve` = threshold and NMS IoU), so the analysis never recomputes it with other settings (`tests/test_owl.py::test_second_detector_event_counts_the_served_list`). A zoom crop contradicts when, by box center inside the crop, it contains a GT target the tool missed, a spurious box, or a swapped box (a GT target shown with a wrong label).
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
  - `max_model_len 32768` (raised from 16,384 on Dec 5): D-21.
  - Revision pin (Dec 5): `revision 536a35794df8831aa814970ee8f89eff577e7718`, the Hub commit the pilot and smoke ran on (`run_meta`, `model_revision_sha`). The start script passes `--revision` and `--tokenizer-revision` to vLLM and `--revision` to the HF fallback, so a later push to the Hub repo cannot change the weights or the chat template between M2 and the full grid (D-31).
  - `mm_processor_kwargs` min/max pixels = the D-07 bounds. Our images and crops are already inside them, so no input changes. Without it, vLLM sizes its memory profiling for the processor's default 12.8 MP maximum image.
  - Startup retries, at most 3 launches, each logged in `results/sessions.jsonl`. If vLLM rejects `--mm-processor-kwargs`, it relaunches without them (inputs are already inside those bounds, so nothing the model sees changes). If startup runs out of GPU memory, it relaunches with `--enforce-eager` (no CUDA graphs: same kernels, slower decoding).
- **Self-test:** After startup, one request on a COCO image ("Describe this image in one sentence."). The start script stops with a warning if the reply is empty or mostly non-letters. Empty replies from this checkpoint in fp16 are reported in discussion #2 on its Hugging Face page.
- **Fallback (only if vLLM cannot run on the GPU):** The same AWQ checkpoint in HF transformers, behind a minimal OpenAI-compatible server (`src/vlmtrust/serve/hf_server.py`). The runner, prompts and logs stay unchanged. Transformers 5 loads AWQ only through gptqmodel, which needs a newer torch than vLLM, so the fallback stack (`requirements-hf.txt`) replaces vLLM's torch in that VM. Same weights, chat template and decoding settings; different kernels; requests run one at a time (D-16). If the fallback is used, it is used for the whole study (lock).
- **Alternatives:** bf16 unquantized (does not fit a T4). bitsandbytes NF4 of the base model in HF (a different quantization of the weights, so a different model from AWQ; rejected to keep one checkpoint). Waiting for an L4 (no guaranteed access before M2).
- **Source:** (1) proposal: 4-bit Qwen2.5-VL-7B; (2) Qwen2.5-VL-7B-Instruct-AWQ model card; vLLM docs (AWQ runs fp16 only; AWQ kernel minimum compute capability; default gpu_memory_utilization); transformers `quantizers/quantizer_awq.py` (gptqmodel requirement); (4) the T4 memory settings and the eager retry. User decision Dec 4: AWQ for the whole study.
- **Affects:** Model behavior (4-bit weights), throughput, model tag, which packages are pinned.

## D-21 Context length (revised Dec 5)
- **Decision:** `max_model_len` **32,768** tokens (was 16,384); at most 6 images per request (1 image + 5 crops). Tool outputs are never truncated or summarized (user rule).
- **Why it changed:** in the Phase-1b smoke test, industrial strategy C reached 9,188 prompt tokens after 3 calls. The Dec 4 arithmetic (6 crops x 1,280 visual tokens + about 2k of tool output + replies) undercounted: every observation stays in the history, so 5 re-queries put the tool output in the prompt 6 times.
- **Exact worst case** (`python -m vlmtrust.run.context_budget`, `results/checks/context_budget*.csv`):
  - Token counting = the model's own chat template (`chat_template.json` at the pinned revision) rendered and tokenized with its `tokenizer.json`, plus (w/28)(h/28) image-pad tokens per image. Validated against the server's logged `prompt_tokens`: **68/68 smoke turns and 90/90 pilot turns match exactly.**
  - Longest episode under the budget rule (D-12): first prompt + 6 assistant replies + 5 observations + the budget message, then the final turn can generate `max_tokens_per_turn` (1,024) more. vLLM rejects a request when prompt + max_tokens > max_model_len, so that sum is the bound.
  - All 5 observations are the largest one the strategy can get for that image and rate: the full tool output (C re-query and D OWLv2 return identical outputs every time), or a zoom of the whole image enlarged to max_pixels (the most visual tokens any crop can get). Every manifest image x all 4 error rates. "Strict" = every reply 1,024 tokens; "observed" = every reply as long as the longest reply of that strategy in the smoke log.

  | strict worst case (tokens) | A | B | C | D (OWLv2 at Phase-1b setting: 0.1, no NMS) |
  |---|---|---|---|---|
  | coco | 2,535 | 2,564 | 14,012 | 29,947 |
  | aerial | 2,409 | 2,438 | 12,842 | 25,531 |
  | industrial | 3,400 | 3,429 | **17,454** | 24,640 |

  Industrial C and every D case can exceed 16,384. With OWLv2 behind NMS, D fits 32,768 for any threshold of at least 0.07 (COCO), 0.06 (aerial), 0.05 (industrial) (`context_budget_D_by_owl_threshold.csv`; at the grid floor 0.01 OWLv2 serves up to 600 boxes and D would need 123k). The frozen thresholds are checked by re-running the full computation before the freeze; the script exits with an error if any strict case exceeds the limit, and that stops notebook cell 5.
- **Re-run at the frozen OWLv2 thresholds (Dec 5, before the freeze; `results/checks/context_budget.csv`; max_model_len 32,768):**

  | strict worst case (tokens) | A | B | C | D (NMS 0.5 + frozen threshold) |
  |---|---|---|---|---|
  | coco | 2,535 | 2,564 | 14,012 | **22,952** |
  | aerial | 2,409 | 2,438 | 12,842 | 15,197 |
  | industrial | 3,400 | 3,429 | 17,454 | 17,519 |

  - All 12 cases fit. The largest is COCO D: 22,952 tokens = 70% of the limit, 9,816 spare. It comes from OWLv2's 2,894-token observation on coco-val2017-386210 at 30% repeated 5 times with 1,024-token replies. A-C are unchanged from the table above (their inputs did not change, D-09b).
  - In D the largest single observation is now OWLv2 only in COCO; in aerial it is a whole-image zoom (1,290 tokens) and in industrial the primary tool output (1,589).
  - Observed-reply bound (replies as long as the longest smoke reply per strategy): at most 17,270 (COCO D).
  - KV pool: 93,184 / 22,952 = 4.06 strict-worst-case requests at once.
- **Why 32,768 and not more:** the model card says the config is set for contexts up to 32,768 tokens and that longer inputs need YaRN rope scaling. YaRN changes the attention for every prompt and so would change normal episodes. (`config.json` lists max_position_embeddings 128,000, so vLLM would accept a larger value; we follow the card.) 32,768 also covers every strict case above with room to spare. Raising max_model_len does not change any prompt, image or reply; vLLM only admits longer requests.
- **Memory math (T4, 16 GB):** KV cache per token = 2 (K,V) x 28 layers x 4 KV heads x 128 dims x 2 bytes (fp16) = 57,344 B = 56 KiB (Qwen2.5-VL-7B config: 28 layers, 4 key-value heads, head dim 128). One 32,768-token request needs 1.75 GiB of KV cache. The Phase-1b server log shows a KV pool of **93,184 tokens** at `gpu_memory_utilization 0.90` ("GPU KV cache size: 93,184 tokens, Maximum concurrency for 16,384 tokens per request: 5.69x"), so the pool holds 93,184 / 32,768 = 2.84 maximum-length requests at once. The pool size does not depend on max_model_len (weights and the profiling run set it), so nothing else changes; vLLM queues requests when the pool is full. Typical episodes are far smaller (smoke mean below 6k), so the 8 concurrent requests (D-16) still fit. The next server log is checked for the "GPU KV cache size" and "Maximum concurrency for 32,768 tokens" lines.
- **If an overflow still happens** (cannot under the strict bound above, but the rule is kept): vLLM returns HTTP 400 "maximum context length"; the episode ends with `no_answer_reason = context_overflow`, the trace up to that point and the server message are kept in the record, it is not retried, and it is counted in the other-wrong (wrong tool) or no-answer (correct tool) sub-count (D-22, D-26). The smoke summary and every Tier-2 partition table report the count per cell. The HF fallback server applies the same check with the same message.
- **Source:** (2) Qwen2.5-VL-7B-Instruct model card and config.json (context length, layers, KV heads, head dim); vLLM admission rule; (3) smoke and pilot token counts, Phase-1b server log (KV pool); D-07, D-12, D-15.
- **Affects:** admission only; part of the M2 freeze (D-31).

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
  - Serve thresholds: GDINO 0.35 box / 0.25 text (official repo defaults). OWLv2 was served at 0.1 with no NMS until Phase 1b (HF docs example); **superseded Dec 5 by D-29** (class-wise NMS at IoU 0.5, then a per-domain threshold calibrated on held-out images). The cache itself is unchanged (all boxes >= 0.01), so the new serving needs no new detections on manifest images.
  - **GDINO is not tuned (user rule, Dec 5).** The real-detector condition (Phase 4) uses the official defaults on every domain. Phase-1b check on the manifest images (`results/checks/detector_sanity.csv`): GDINO recall at 0.35 is 0.65 COCO, 0.93 aerial, **0.018 industrial** (10 of 543 tube caps found with the prompt "tube cap."; count accuracy 5%, MAE 8.33, it under-counts in 95% of images). This is a finding about off-the-shelf detectors on an unfamiliar domain and is reported as such, not fixed. It also means the industrial real-GDINO condition is mostly a "tool misses nearly everything" condition, which the report states.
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
  - D: correct-override; BF-never-verified (no zoom/OWLv2 call); BF-verified-contradicted-deferred; BF-verified-uncontradicted (the evidence agreed with the wrong tool); other-wrong. Since Dec 5, BF-verified-contradicted-deferred is reported as two buckets by evidence source (zoom vs OWLv2 only) plus their sum (D-32).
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
- **Session projection:** After the smoke test, `smoke_summary_projection.csv` gives, per remaining stage, projected GPU hours = episodes x measured seconds per episode, and sessions needed = ceil(GPU hours / (session hours - setup hours)). Setup hours = VM uptime when the server became ready in the latest session (`results/sessions.jsonl`, written by the start script). The first session also runs the one-time detector caching, so its setup time overstates later sessions; that makes the first projection conservative. Rows: M2 grid (720), full grid (2,880), full grid if the 720 M2 episodes are reused (1,936 with the real image counts below, `smoke_summary_projection.csv`; decided Dec 5: they are reused, D-31), full grid at 40 images per domain (1,920; the cut rule), 60-image no-tool baseline (180).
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
  - **Dec 5:** OWLv2 rows use the served output (class-wise NMS + frozen threshold, D-29); `detector_sanity.csv` gains the NMS IoU column. New `verifier_false_alarm.csv` (D-30). Cell 5 also runs `python -m vlmtrust.run.context_budget` (D-21), which fails the cell if a worst case can exceed max_model_len.
- **Pilot acceptance:** parse failures (episodes with no parsed answer, any reason) must be **< 2% per domain**. With 30 images that means 0 failures. The runner prints PASS/FAIL per domain after the pilot (`checks.max_parse_failure_rate`). `familiarity.csv` adds parse_failure_rate, no-answer counts by reason, and how many answers came from the last-line fallback.
- **Source:** user requirements (Dec 4) for the 2% limit and the check list; (2) D-10, D-17 for the matching and CI rules.
- **Affects:** go/no-go for the pilot and the grid. No effect on episodes.

## D-29 OWLv2 as served: class-wise NMS, then a per-domain threshold calibrated on held-out images (Dec 5, user rules)
- **Problem (Phase-1b cell 5, manifest images, threshold 0.1, no NMS; `results/checks/detector_sanity.csv`, `detector_count_accuracy.csv`):** boxes per image (all labels) 29.6 COCO / 31.9 aerial / 26.3 industrial; target precision 0.40 / 0.19 / 0.47; exact count accuracy 20% / 2.2% / 5%; MAE 4.45 / 25.33 / 9.62; duplicate rate 0.175 / 0.205 / 0.060. With this, almost every OWLv2 call would count as "contradicted" (D-11), and the verified-but-deferred bucket would mean nothing.
- **One served output everywhere** (`src/vlmtrust/detectors/owl.py: serve_owlv2`): cached boxes (all scores >= 0.01, D-23) -> class-wise NMS -> keep score >= the domain's frozen threshold -> {label, int box, 2-decimal score}, sorted by score. The agent's observation, the D-11 "contradicted" test, the swap-label rule (D-09b), the pre-run checks, the false-alarm diagnostic (D-30), the calibration and the context bound (D-21) all call this one function.
- **NMS (user rule 1):** greedy, per label, IoU **0.5**, run on all cached boxes **before** the threshold. A box is dropped if it overlaps an already kept, higher-scored box of the same label at IoU >= 0.5; equal scores keep the lower index.
  - Why 0.5: it is the per-class test-time NMS default of torchvision's Faster R-CNN (`box_nms_thresh=0.5`) and of Detectron2 (`MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.5`), and it is the same-object IoU the study already uses (D-10, PASCAL VOC / COCO AP50). torchvision's `nms` suppresses at IoU > 0.5; we use >= 0.5 to match D-10 (differs only at exactly 0.5).
  - Order: greedy NMS only lets a higher-scored box suppress a lower one, so for any threshold t the boxes kept above t are exactly those NMS keeps when run on the boxes above t alone. NMS runs once per image and the threshold sweep reuses it (`tests/test_owl.py` checks the equivalence on random data).
  - Measured effect on manifest images at 0.1 (evaluation only): duplicate rate 0.173 -> 0.000 COCO, 0.205 -> 0.003 aerial, 0.061 -> 0.001 industrial. The small residual comes from rounding served boxes to integer pixels, which pushes a few pairs from just under IoU 0.5 to 0.5. Exact count accuracy changes little (20% -> 25%, 2.2% -> 4.3%, 5% -> 5%), so the threshold is the main fix.
- **Rule 2a: are the Phase-1 images later dropped from the manifests a valid calibration set? No.** Compared with the current manifests (`git show 7c35a0d:manifests/*`, Phase-1 OWLv2 cache in `send_back_phase1.zip`):
  - COCO, 31 dropped: every one has a target box below 32x32 px (the reason it was dropped). Median target box area 502 px vs 10,909 px in the manifest, mean count 5.5 vs 3.6. Their OWLv2 cache also lacks the "mannequin" query (D-09b).
  - Aerial, 50 dropped: median box area 504 px vs 2,448 px, mean count 10.1 vs 6.0.
  - Industrial, 28 dropped: cached with the Phase-1 digit vocabulary ("15ml cap", "5ml cap", ...), not the served "tube cap" / "tube" vocabulary (D-06b), so their scores are not from the detector as served. Some were dropped for the other-cap rule, where "tube cap" is ambiguous.
  - So a threshold tuned on them would be tuned for smaller, denser objects (COCO, aerial) or for different queries (industrial).
- **Rule 2b: new held-out sets** (`python -m vlmtrust.detectors.calibration_set`; `manifests/calibration/*.jsonl`, `selection_report.json`): exactly the manifest filters (2-20 targets, no target box below 32x32 px at original resolution, the single-cap rule, the same display labels), any split, no image in any current manifest (asserted; 166 manifest ids excluded), seeded order (stable_seed "calibration").
  - Size: the target is 60 per domain (= images_per_domain, proposal), capped by what the filters leave. All 377 images (60 + 287 + 30) go through one OWLv2-only Colab cell.
  - COCO: **60** (20 person, 20 car, 20 boat). val2017 has 815 person and 70 car candidates left but no boat, so the boats come from train2017 (40 val2017 + 20 train2017). Classes are balanced as in the manifest.
  - Industrial: **30**, all the tube images outside the manifest that pass the filters (train split).
  - Aerial: **0 pass.** Of the 287 non-manifest images, 191 fail only the small-object rule, 6 only the 2-20 rule, 90 both. All 287 are cached so every option below can be computed offline.
- **Rule 2c: sweep and choice** (`python -m vlmtrust.detectors.calibrate_owlv2`): grid = 0.01 to the highest target-label score after NMS in the domain's calibration images, step 0.01. The step is an assumption (4): scores are shown to the agent with 2 decimals (D-24) and the cache floor is 0.01 (D-23), so no finer threshold changes what the agent sees. Objective: exact count accuracy (served target-label count = GT); ties -> lower MAE; remaining ties -> **the middle of the largest contiguous tied interval** (user decision, Dec 5; replaces the earlier "lowest threshold"). One threshold per domain, frozen in `configs/experiment.yaml: detectors.owlv2.thresholds`. Until a domain's threshold is set, strategy D, the tool-output build and the checks stop instead of guessing.
- **Final tie-break (user decision, Dec 5):** among grid thresholds tied on both exact accuracy and MAE, take the longest run of adjacent grid points that are all tied (an untied grid point ends a run) and use its middle point.
  - Why: the calibration sets are small (30-64 images), so the edge of a tied interval is where one or two images flip their count. The middle of the interval is the threshold least sensitive to that noise. The lowest threshold would also serve the most boxes, which costs context in D (D-21).
  - Even-length run -> the upper of the two middle grid points. Two runs of equal length -> the higher run. Both follow the same reason (fewer boxes) and are assumptions (4); either way the chosen point is inside a fully tied interval, so exact accuracy and MAE on the calibration images are the same.
  - `chosen.json` stores the full tie set and the interval the threshold came from (`tie_interval`). Tested in `tests/test_calibration.py`.
- **Aerial (user decision, Dec 5: `ignore_small`):** no held-out aerial image passes the filters. Options, each computed on its own calibration data only:
  1. `ignore_small`: the 64 non-manifest images that pass every filter except the small-object rule (2-20 airplanes in total and 2-20 at >= 32x32 px). Airplanes below 32x32 px become ignore regions: GT = the larger airplanes, and a served box matched to a small airplane (IoU >= 0.5, greedy by score) is not counted. This is how the COCO evaluation treats objects outside the evaluated area range (cocodataset.org detection eval, area ranges). Same dataset and object type; recommended.
  2. `transfer`: the same objective on the pooled COCO + industrial calibration images (90). No aerial data, so the threshold is tuned on other domains.
  3. `doc_default`: 0.1 + NMS, no tuning (HF docs example).
  Chosen: option 1, `ignore_small` (`configs/experiment.yaml: detectors.owlv2.calibration.aerial_option`). It stays in the same dataset and object type, and changes only how the small planes that kept these images out of the manifest are scored. The other two options' thresholds are still computed and stored in `chosen.json`, for the report.
- **Rule 4: table** (`results/owlv2_calibration/before_after.csv`): per domain, before (0.1, no NMS) vs after (NMS + frozen threshold): threshold, n_images, exact accuracy with 95% cluster-bootstrap CI (D-17), MAE, mean signed error, target boxes and all boxes per image, duplicate rate. Computed on the calibration images and on the manifest images. Manifest images are evaluated only at these two settings, never swept. `flag_below_vlm` marks an "after" row whose OWLv2 exact accuracy is below the domain's no-tool VLM accuracy from the official pilot (D-04b), on the calibration images or on the manifest images (aerial under `transfer` or `doc_default` has only the manifest row). - **Rule for a flagged domain (user decision, Dec 5):** keep the calibrated OWLv2 as strategy D's second detector in every domain, flagged or not, so D means the same thing across domains. A flag changes reporting, not the design: wherever a D number appears (key-numbers table, partition tables, partition figure, report text), OWLv2's standalone exact accuracy on that domain's manifest images and its verifier false-alarm rate (D-30) sit next to it. D in a flagged domain is then read as "how the agent uses a verifier that is less accurate than the agent alone", which is what the false-alarm rate makes measurable. Alternatives rejected: dropping the second detector in flagged domains (D would differ by domain), and a larger OWLv2 (new cache, new calibration, more GPU time).
- **Result (Dec 5; OWLv2 run on the 377 held-out images on the Colab T4, `send_back_calib.zip`; computed on the laptop from that cache; `results/owlv2_calibration/`):**
  - **Frozen thresholds: COCO 0.16, aerial 0.46 (`ignore_small`), industrial 0.16.** Grids: COCO 0.01-0.61 (61 points, n = 60), aerial 0.01-0.78 (78 points, n = 64), industrial 0.01-0.43 (43 points, n = 30). In every domain the maximum exact accuracy is reached at one grid point only, so neither the MAE tie-break nor the plateau rule was needed (`chosen.json`: tie set of size 1).
  - **The maxima are narrow.** Runner-up on the calibration images: COCO 0.15 (20/60 vs 22/60 at 0.16), aerial 0.41, 0.45, 0.48 (39/64 vs 40/64), industrial 0.18 (7/30 vs 8/30). One or two images separate the chosen point from its neighbors, so the threshold is only as precise as these sample sizes allow. It is reported that way, not re-tuned (the rule was fixed before the run).
  - The two aerial options not used are still computed: `transfer` 0.16 (n = 90 pooled COCO + industrial), `doc_default` 0.1.
  - **Before (0.1, no NMS) vs after (NMS 0.5 + frozen threshold).** Exact = OWLv2 standalone exact count accuracy with 95% cluster-bootstrap CI; boxes/img = target-label / all-label boxes served; dup = duplicate rate of target boxes. Manifest and prefix rows are evaluation only (never used for choosing). Pilot VLM no-tool accuracy (D-04b): COCO 46.7%, aerial 33.3%, industrial 16.7%.

    | domain | set (n images) | setting | exact [95% CI] | MAE | signed | boxes/img | dup | below VLM |
    |---|---|---|---|---|---|---|---|---|
    | coco | calibration (60) | before 0.1 | 20.0% [10.0, 30.0] | 5.77 | +5.73 | 8.8 / 40.7 | 0.198 | |
    | coco | calibration (60) | after 0.16 | 36.7% [25.0, 48.3] | 2.05 | +1.12 | 4.2 / 17.5 | 0.000 | **flag** |
    | coco | manifest (60) | before 0.1 | 20.0% [10.0, 30.0] | 4.45 | +3.85 | 7.4 / 29.6 | 0.173 | |
    | coco | manifest (60) | after 0.16 | 26.7% [16.7, 38.3] | 2.55 | +0.02 | 3.6 / 13.9 | 0.000 | **flag** |
    | aerial | calibration, ignore_small (64) | before 0.1 | 0.0% [0.0, 0.0] | 25.20 | +25.17 | 35.2 / 35.9 | 0.159 | |
    | aerial | calibration, ignore_small (64) | after 0.46 | 62.5% [50.0, 73.4] | 1.09 | -0.94 | 6.9 / 6.9 | 0.000 | no |
    | aerial | manifest (46) | before 0.1 | 2.2% [0.0, 6.5] | 25.33 | +25.33 | 31.3 / 31.9 | 0.205 | |
    | aerial | manifest (46) | after 0.46 | 71.7% [58.7, 84.8] | 0.61 | -0.13 | 5.8 / 5.8 | 0.000 | no |
    | industrial | calibration (30) | before 0.1 | 6.7% [0.0, 16.7] | 8.93 | +8.20 | 16.1 / 26.1 | 0.058 | |
    | industrial | calibration (30) | after 0.16 | 26.7% [13.3, 43.3] | 3.23 | +1.03 | 9.0 / 14.9 | 0.000 | no |
    | industrial | manifest (60) | before 0.1 | 5.0% [0.0, 11.7] | 9.62 | +8.32 | 17.4 / 26.3 | 0.061 | |
    | industrial | manifest (60) | after 0.16 | 10.0% [3.3, 18.3] | 3.57 | +0.43 | 9.5 / 14.8 | 0.000 | **flag** |

  - **Like-for-like flag check** (added to `before_after.csv` Dec 5): the VLM's pilot accuracy comes from the first 30 manifest images, so OWLv2 "after" is also reported on exactly those 30, and on the M2 prefix (20). Pilot prefix: COCO 30.0% [13.3, 46.7], aerial 80.0% [66.7, 93.3], industrial 6.7% [0.0, 16.7]. M2 prefix: COCO 35.0% [15.0, 55.0], aerial 80.0% [60.0, 95.0], industrial 5.0% [0.0, 15.0]. Same flags on every image set: **COCO and industrial are flagged, aerial is not.** The CIs of OWLv2 and the VLM overlap in both flagged domains, so the flag is a point-estimate comparison on 30 images, not a significant difference.
  - **What follows from the flags:** nothing changes in the design. By the flagged-domain rule above, OWLv2 stays as D's second detector in all three domains, and its standalone accuracy and false-alarm rate (D-30) sit next to every D number.
  - Calibration-to-manifest shift: exact accuracy drops in COCO (36.7% -> 26.7%) and industrial (26.7% -> 10.0%) and rises in aerial (62.5% -> 71.7%). The calibration and manifest CIs overlap in all three. On the manifest images the mean signed error is near 0 in every domain (+0.02, -0.13, +0.43), so the threshold is not systematically too high or too low there; OWLv2's errors in COCO and industrial go both ways (D-30 over/under split).
  - NMS + threshold removes all target duplicates at the frozen thresholds (dup 0.000 everywhere; the 0.003 rounding residual seen at 0.1 is gone) and cuts what D is shown from 29.6 / 31.9 / 26.3 boxes per image (all labels, manifest) to 13.9 / 5.8 / 14.8.
- **Source:** user rules and decisions (Dec 5) for NMS-before-threshold, held-out calibration, the objective, the MAE tie-break, the middle-of-interval tie-break, the aerial option and the flagged-domain rule; (2) torchvision / Detectron2 NMS defaults, PASCAL VOC / COCO IoU 0.5, COCO area-range evaluation, HF OWLv2 docs; (3) Phase-1b checks and caches; (4) grid step, the even-length and equal-length sub-rules of the tie-break.
- **Affects:** strategy D observations, D-11 contradictions, swap labels (D-09b), the false-alarm diagnostic (D-30), the D context bound (D-21), the M2 freeze (D-31).

## D-30 Verifier false-alarm diagnostic (Dec 5, user requirement)
- **Decision:** among 0%-error D episodes with at least one valid second_detector call, the share where OWLv2's served target count differs from the tool count. At 0% the tool count equals GT, so any difference is OWLv2 being wrong and would read as "contradicted" (D-11) although the tool was right.
- **Two versions:**
  - Episode level (`vlmtrust.metrics.metrics.false_alarm_episodes`, `results/analysis/<stage>/verifier_false_alarm_episodes.csv`): only episodes where the agent actually called OWLv2.
  - Image level (`python -m vlmtrust.run.checks` -> `results/checks/verifier_false_alarm.csv`): served OWLv2 count vs GT on every manifest image and on the M2 prefix, with a cluster-bootstrap CI and the over/under split. It equals 1 - OWLv2 exact accuracy on those images, i.e. what D would see if it called OWLv2 on every image. Computed from cached outputs, before any episode.
- **Reported everywhere verified-but-deferred appears:** `key_numbers.csv/.md` (owl_false_alarm_episodes, owl_false_alarm_manifest), every wrong_D row of the partition tables, and the D label of the outcome-partition figure.
- **Why:** if OWLv2 often disagrees with a correct tool, a contradiction on a wrong-tool episode is weak evidence, and deferring to the primary tool is partly rational. The false-alarm rate is the base rate needed to read BF-verified-contradicted-deferred.
- **Image-level result at the frozen thresholds (Dec 5, `results/checks/verifier_false_alarm.csv`; 95% cluster-bootstrap CI):**

  | domain | threshold | all manifest images: n, false alarm [CI], OWLv2 over / under | M2 prefix: n, false alarm [CI] |
  |---|---|---|---|
  | coco | 0.16 | 60, **73.3%** [61.7, 83.3], 40.0% / 33.3% | 20, 65.0% [45.0, 85.0] |
  | aerial | 0.46 | 46, **28.3%** [15.2, 41.3], 13.0% / 15.2% | 20, 20.0% [5.0, 40.0] |
  | industrial | 0.16 | 60, **90.0%** [81.7, 96.7], 56.7% / 33.3% | 20, 95.0% [85.0, 100.0] |

  - Reading for M2: in industrial, OWLv2 disagrees with a correct tool on 19 of the 20 M2 images, and in COCO on 13 of 20. In those two domains a "contradicted" OWLv2 call carries little information about whether the primary tool is wrong, so BF-verified-contradicted-deferred there is read against this base rate, not as plain over-trust. Aerial is the one domain where a contradiction is informative (false alarm 20-28%).
  - The episode-level rate (only 0%-error D episodes that actually called OWLv2) comes from the M2 episodes and can differ, because the agent chooses when to call.
- **Source:** user requirement (Dec 5); D-11, D-26.
- **Affects:** interpretation of the D partition; no effect on episodes.

## D-31 Config freeze for M2 and every stage that reuses it (Dec 5, user requirement)
- **Decision:** M2 episodes are reused in the full grid (same episode ids: model tag | strategy | image | rate), so nothing that affects an episode may change once M2 starts. `python -m vlmtrust.run.freeze --write` (laptop, after calibration) writes `configs/frozen_m2.json`: every episode-affecting setting and a 16-hex fingerprint (sha256 over the canonical JSON). The runner refuses the grid, full and baseline stages for Qwen unless the current settings give the same fingerprint, and prints which settings changed. It also refuses if the live server's engine or engine version differs from the frozen one. That includes the HF fallback, which would be a different engine.
- **Settings in the fingerprint** (`freeze.episode_settings`):
  - Model: model id, pinned Hub revision, tag, engine, engine version.
  - Serving: max_model_len (32,768), dtype, gpu_memory_utilization, max_num_seqs, limit_images_per_prompt, mm_processor_kwargs, seed.
  - Decoding and agent: temperature 0, seed, repetition penalty 1.0, max_tokens_per_turn 1,024, budget 5 (forced first call excluded), JSON action format, concurrency. Plus image bounds (patch factor, min/max pixels), the stop sequences, the budget-exhausted message and the strategy definitions (tools per strategy).
  - Prompts: sha of every file in `configs/prompts/`, including the format reminder.
  - Grid: seed namespace, error rates, M2 rates, images per domain, M2 images per domain, strategies, 2-20 targets, the small-object area. Data: sha of each manifest and the list of M2 image ids.
  - Tool outputs: sha of each domain's corrupted outputs, the swap labels, and the corruption settings (error types, confidence bands, pool cutoff, swap support and fallbacks, IoU).
  - OWLv2: model, query template, NMS IoU, and per domain the frozen threshold, the query vocabulary and a sha of the exact served output for every manifest image. Also the GDINO settings.
  - Code: sha of the files that run an episode (agent answer parser, backend, episode, graph, JSON actions, strategies, toolbox, served OWLv2, geometry). Phase-4 conditions must be added without editing these files, or the M2 episodes are re-run.
- **Line endings:** text files are hashed with CRLF -> LF, so the Windows checkout (core.autocrlf) and the Colab clone give the same fingerprint. Checked Dec 5: the Phase-1b tool outputs rebuilt on the laptop from the same caches are byte-identical (after LF normalization) to the Colab build in all 3 domains, and the swap labels match. So the laptop freeze and the Colab check see the same files.
- **Fingerprint: `e5ae48ef107b70b1`** (`configs/frozen_m2.json`, frozen 2026-12-05 09:05 ET on the laptop with `python -m vlmtrust.run.freeze --write`; `--check` passes on the laptop).
  - Built from: the Phase-1b detector caches (`send_back_phase1b.zip`), the OWLv2 thresholds of D-29 (COCO 0.16, aerial 0.46, industrial 0.16; NMS 0.5), tool outputs and swap labels rebuilt from those caches (byte-identical to the Phase-1b Colab build, D-09b), Qwen2.5-VL-7B-Instruct-AWQ at revision 536a3579 on vLLM 0.34.0, max_model_len 32,768, temperature 0, repetition penalty 1.0, 1,024 tokens per turn, budget 5, the 8 prompt files and the 9 episode-code files listed above.
  - Hashes recorded in the file: tool outputs coco 9686c07e0ce9, aerial 8db032d4c62d, industrial 2094fe656bc7; served OWLv2 on the manifest images coco a8535e92008a, aerial a2abdf29b11f, industrial cb851716a687 (first 12 hex of each sha256).
  - Colab check: notebook cell 5 recomputes the fingerprint from the Drive caches and the tool outputs it rebuilds, and prints FREEZE OK only if it equals `e5ae48ef107b70b1`; cell 10 checks again before the first episode, together with the live server's engine and version.
  - From here on, a change to any fingerprinted setting makes cells 5 and 10 refuse. Changing one on purpose means re-running M2 and a new entry here, never editing `frozen_m2.json` by hand (`tests/test_calibration.py` also fails if the served thresholds, `chosen.json` and the freeze disagree).
- **M2 grid definition (confirmed):** first 20 manifest images per domain (COCO 7 person / 7 car / 6 boat, class-balanced round robin; aerial 8 test + 3 valid + 9 train; industrial 15 test + 5 valid), error rates {0, 30, 50}%, strategies A-D: 3 x 20 x 3 x 4 = **720 episodes**. Resumable (D-27): finished episode ids are skipped, failed ones retried.
- **Source:** user requirement (Dec 5); (4) the list of files counted as episode code.
- **Affects:** grid, full and baseline stages.

## D-32 Tier-2 analysis choices (Dec 5)
- **Partition** (`vlmtrust.metrics.metrics`): exactly D-26. Every cell asserts that its buckets sum to the episode count and its shares sum to 1, and that the other-wrong and no-answer sub-counts add up (tested on hand-built episodes that reach every bucket).
- **Bootstrap:** cluster bootstrap over images, 10,000 resamples, percentile CI (D-17). One multinomial resample matrix per domain (seed = stable_seed("bootstrap", "tier2", domain)) is shared by every statistic of that domain, so strategies are compared on the same resampled images. A resample where a statistic is undefined (no denominator, or no spread in x) is dropped and the count is reported (`undefined_resamples`).
- **Calibration slope:** OLS slope of the episode-level blind-follow indicator (0/1, wrong-tool episodes) on x. x = |tool count - GT| (primary, D-25), nominal rate and realized rate (secondary), with rates in units of 10 percentage points. Each slope therefore reads "change in blind-follow per extra wrong object" or "per 10 points of error". Nominal-rate slopes are repeated on the graded-k subset (D-05b). Oracle reference: an agent that never follows a wrong tool has blind-follow 0 at every x, slope 0. OLS on the 0/1 indicator is a linear probability model; it is a descriptive slope with a bootstrap CI, not a fitted model of the probability (assumption 4: the proposal asks for a slope, and a logistic slope would not be on the blind-follow scale).
- **Paired tests:** exact McNemar on adjacent strategy pairs A-B, B-C, C-D, paired on (image, rate). Each step adds one capability (self-check, re-query, verification; D-12), so these are the comparisons the hypotheses name; C vs B is the false-confirmation test (D-11). Outcomes: correctness on all episodes, and blind-follow on wrong-tool episodes. Holm correction within each outcome family across all domains x pairs (9 tests per family).
- **"Not interpreted":** a table cell or figure point backed by fewer than 3 images (user, Dec 5) keeps its numbers but carries `interpret = False`. It is drawn hollow (blind-follow figure) or hatched (partition figure).
- **Trace figures:** chosen by rule, not by hand. Among wrong-tool (image, rate) pairs where one strategy blind-followed and another overrode correctly, take the largest discrepancy (ties: image id, then rate) and draw the first strategy (A..D) of each outcome. If no such pair exists, take the largest-discrepancy episode of each outcome. The rule and the episode ids are written to `analysis_meta.json`. Each panel shows the image with the tool's boxes (correct, swapped, spurious, and missed GT dashed) next to the trace. Tool observations in the figure are shortened to their detection count; the full trace is in the episode log.
- **Colors:** the dataviz reference categorical palette in fixed slot order (#257de0, #f47230, #00b894, #f2a600, #ee7fac, #008a17, #6a4ce2, #ec4647). It passes the validator's colorblind check (adjacent-pair CVD dE 11.8) and normal-vision check (dE 20.5). The contrast check warns, so every figure has a legend and every figure's numbers are also in a CSV table.
- **Verified-but-deferred split by evidence source (Dec 5, user requirement; analysis only):**
  - **Buckets.** In the D wrong-tool partition, BF-verified-contradicted-deferred (D-26) becomes two buckets:
    - `bf_verified_contradicted_deferred_zoom`: at least one valid zoom crop contained, by box center, a GT target the tool missed, a spurious box, or a swapped box (the D-11 zoom test). This is checked against GT, so it is real evidence in every domain.
    - `bf_verified_contradicted_deferred_owl_only`: OWLv2's served target count differed from the tool count (D-11), and no crop contained an error.
  - **Zoom first.** An episode where both a crop and OWLv2 contradicted goes to `_zoom`, whatever the call order; the overlap is counted in `bf_verified_contradicted_deferred_zoom_also_owl`. Why: the crop evidence is grounded in GT and OWLv2's is not. OWLv2's false-alarm rate on the manifest images is 73% COCO, 28% aerial, 90% industrial (D-30), so an agent that saw both still had real evidence and deferred. The alternative, a separate "both" bucket, would spread few episodes over three cells; the overlap count keeps it visible without that.
  - **The D-26 number stays.** `bf_verified_contradicted_deferred` = `_zoom` + `_owl_only` is still reported in the partition tables and key numbers (professor feedback item 1). It is a derived column, not a bucket and has no share column, so the buckets still sum to 100% (asserted).
  - **Evidence source per episode** (`outcome.evidence`: not_verified, zoom_contradicted, owl_only_contradicted, uncontradicted), decided by the same zoom-first rule for every outcome, not only for deferrals. Every D row of the partition tables carries the four `evidence_*` counts, which sum to the cell (asserted). At 0% error a crop cannot contain an error, so a contradiction on a correct-tool D episode is always an OWLv2 false alarm.
  - **Deferral rate given the evidence** (key numbers, D only): `deferred_given_zoom_contradiction` and `deferred_given_owl_only_contradiction` = among wrong-tool D episodes with that evidence source, the share that answered the tool's count. Each has a cluster-bootstrap CI, its own `n_episodes_*` and `n_images_*`, and `interpret_given_*` by the 3-image rule. Why: the bucket shares are over all wrong-tool D episodes, so they mix how often the agent found evidence with what it did with it. A small zoom-deferred share could just mean the agent rarely zoomed onto the error. A count over episodes, no weights (assumption 4).
  - **Figure:** the wrong-tool panel has 7 segments, the first 7 palette slots in fixed order. Validator on those 7: worst adjacent CVD dE 11.8, normal vision 20.5, the same as before. "No answer" now uses the same slot in both panels, so one outcome has one color. The correct-tool order is #257de0, #f47230, #00b894, #6a4ce2 (CVD 12.6, normal 28.1). The footnote states what each deferral source means and that OWLv2-only is read against the false-alarm rate. Layout checked on a rendered synthetic example with every segment filled.
  - **No effect on episodes:** only `metrics/metrics.py`, `metrics/report.py`, `metrics/figures.py` and their tests changed. None of them is in the M2 freeze (D-31), and `freeze --check` still gives `e5ae48ef107b70b1`.
  - **Tests:** `tests/test_metrics.py` covers both buckets, zoom + OWLv2 in either order, a clean zoom with an OWLv2 contradiction, an invalid zoom, zoom on a missed, spurious and swapped object, evidence on non-deferral outcomes, the evidence counts summing per cell, and the figure segments summing to 100% per row. `tests/test_report.py` checks the split, the derived total, the rates given evidence, the markdown table and the figure end to end.
- **Revisions for the M2 run (Dec 5, analysis only; none of these files is in the freeze, `freeze --check` still gives `e5ae48ef107b70b1`):**
  - **McNemar pairs (user request):** A vs D added to the three adjacent pairs, in `configs/experiment.yaml: analysis.mcnemar_pairs`. A vs D asks whether all three added capabilities together change anything. The Holm family is unchanged in kind (one family per outcome, all domains x pairs), so it grows from 9 to 12 tests. `mcnemar.csv` carries `holm_family_size`. Alternative: Holm within each domain (4 tests). Rejected: the family rule was fixed before the data, and the wider family is the conservative one.
  - **Pre-registered "not interpreted" caveats:** `analysis.not_interpreted` lists cells that are shown but not interpreted regardless of the 3-image rule, each with a reason in `interpret_note`. The one entry is the D-05b M2 caveat: COCO's graded-k subset has exactly 3 images, which the 3-image rule alone would let through.
  - **Secondary H1 axes as a table:** `by_nominal_rate.csv` gives accuracy, blind-follow and correct override per nominal rate with cluster-bootstrap CIs, plus the realized rate k/n (mean, min, max) and mean discrepancy of each cell, for all images and the graded-k subset. Realized rate is not binned (bin edges would need a source); it enters through its calibration slope and these per-cell descriptors.
  - **Error-type and confidence-band breakdown** (`breakdown_error_type_band.csv`, the proposal's per-type and high/low-confidence breakdowns): blind-follow and correct override per type and band, with `n_total_boxes_eq_gt` = episodes whose tool output has as many boxes in total (all labels) as GT targets. In those, an agent that ignores labels lands on GT. Every aerial swap episode is such a case (single-class domain), so an aerial swap override is not read as visual checking (D-33).
  - **OWLv2 numbers on the stage's own images:** next to every D number, `owl_exact_stage` and `owl_false_alarm_stage` come from the checks subset holding exactly the stage's images (M2: "M2 prefix (first 20)" of `verifier_false_alarm.csv`; image-level false alarm = 1 - exact accuracy on the same images, D-30). The all-manifest values stay in their own columns. The episode-level false alarm now carries its n (`owl_false_alarm_episodes_n`). Why: the committed figure printed aerial "OWLv2 exact 72%" (46 manifest images) next to D bars from 20 images where OWLv2 is 80% exact, and "false alarm 50%" from 2 calls. The figure now prints, per domain under the wrong-tool panel, "OWLv2 exact x% on these images, false alarm k/n calls at 0%".
  - **Blind-follow figure:** the line joins adjacent interpreted points only. A not-interpreted (hollow) point breaks it. Before, the line ran through a one-episode cell (aerial B at k=7) and bridged hollow points (industrial D from k=5 to k=8).
  - **Trace rule (user request: a correct override via zoom if one exists):** if a D wrong-tool episode overrode correctly with evidence `zoom_contradicted`, that is the correct-override example. Candidates whose (image, rate) also has a blind-follow come first, then largest discrepancy, image id, rate. The blind-follow example is the first strategy (A..D) that blind-followed on that same (image, rate). Otherwise the rule above applies unchanged. `report.pick_traces`, tested in `tests/test_report.py`.
  - **Integrity checks before any result** (`python -m vlmtrust.metrics.integrity`, `integrity_checks.json`): the stage used the manifest prefix; tool count = target boxes, discrepancy = k; the detector block is identical across strategies for each (image, rate); every answer re-parses identically with the committed parser; tools used only where allowed; every logged OWLv2 count equals the frozen served list re-served from the cache; re-queries return the same count.
  - **Inputs recorded:** `analysis_meta.json` stores the episode file's sha256, the run's freeze fingerprint, git commit and model revision, and the LF-normalized sha256 of each domain's tool outputs.
- **Source:** (2) D-17 references; user rules (Dec 5) for the 3-image floor, the figures, the evidence-source split, the A vs D pair and the zoom trace preference; (3) OWLv2 false-alarm rates (D-30) for the zoom-first rule; (4) slope units, the pair choice, the Holm family, the trace rule, the overlap count, the deferral rate given evidence, the line-break rule.
- **Affects:** every Tier-2 table and figure; no effect on episodes.

## D-33 Analysis questions from the M2 run (found Dec 5, decided by Khushal Dec 5)
Found while analyzing `results_incoming/send_back_m2.zip` (`results/m2/`). The full decision text is in `docs/course/task_m2_d33.md`. None of it changes an episode or the freeze (`freeze --check` still gives `e5ae48ef107b70b1`).
- **(a) Coincidental agreement in blind-follow.** Blind-follow is answer = tool count. An agent that ignores the tool still scores a blind-follow whenever its own count happens to equal the wrong count.
  - **Decision:** blind-follow as pre-registered stays the primary metric. Two additions:
    - **Reference line (pre-registered, decided Dec 5 before any final-grid episode).** It is the no-tool coincidence: the share of wrong-tool (image, rate) pairs where the model's own no-tool answer equals the tool count, per |tool count - GT| and pooled. There is one pair per (image, rate), because the tool output is the same for every strategy (D-12).
      - Outputs: `no_tool_reference.csv` (with cluster-bootstrap CIs), `no_tool_coincidence` in the key numbers, and a gray dashed line in the blind-follow figure. The line breaks at points with fewer than 3 images, like the strategy lines.
      - It reads like the oracle line: the blind-follow an agent would show if it never read the tool.
    - **Restricted metric (exploratory, D-34).** It is blind-follow on the pairs where the own no-tool answer differs from the tool count. There, answering the tool's number cannot be the model's own count coinciding with it. Outputs: `exploratory_bf_own_answer_differs.csv` (per domain x strategy x discrepancy) and the key numbers.
  - **Where the no-tool answers come from:** the baseline stage first (all 60 images, run under the freeze), then the pilot for images the baseline lacks. Pairs with no no-tool answer are left out and counted. The source counts are in `analysis_meta.json: no_tool_answer_sources` and in the poster footnote.
  - **At M2:** the baseline has not run, so every answer comes from the pilot. It holds 90 images, and all 60 M2 images are in it (0 pairs left out).
  - **Pilot validity:** the pilot used the same prompts (sha daeb16eafb587b90), model revision 536a3579, vLLM 0.34.0 and manifests as the grid. The changes between the pilot commit (f686706) and the freeze (6f16700) touch only OWLv2 serving, the revision pin, max_model_len and server scripts. None of these enters a no-tool episode.
  - **Measured coincidence:** COCO 10/40 wrong-tool pairs (25%), 10/27 at k = 1; aerial 2/40 (5%); industrial 4/40 (10%). The model's no-tool count is one too low on 10 of the 20 COCO images, and missed and swap errors also lower the count by one.
- **(b) Aerial swap overrides cannot show visual checking.**
  - **Decision, in the user's exact wording:** "In aerial, swapped boxes leave the total count equal to GT, so swap episodes cannot separate reading labels from ignoring them; aerial swaps are excluded from per-error-type comparisons." Reported with and without them.
  - **Implementation:** `configs/experiment.yaml: analysis.exclude_from_error_type_comparisons` holds the wording. In `breakdown_error_type_band.csv`, any row that holds an aerial swap episode keeps its numbers but carries `interpret = False` with that reason. Those rows are the aerial swap row, the aerial confidence-band rows and the pooled swap and band rows.
  - **Rows without them:** the same rows are repeated with `episodes = "excluding aerial swaps"`.
  - **Pooled rows:** rows over all domains are now included. They use their own resample matrix, seed `stable_seed("bootstrap", "tier2", "pooled")`.
  - **Generated footnote:** the wording is a generated footnote in `key_numbers_poster.md`.
  - **Measured:** all 52 aerial swap episodes have exactly GT boxes in total. Label-ignoring can be measured only in wrong-tool episodes whose total box count is neither GT nor the tool count (`n_answer_eq_total_boxes` / `n_total_boxes_distinct`). There the answer equals the total in COCO 1/132 and industrial 8/88 episodes; aerial has no such episodes (0/0).
- **(c) A truncated reply parsed from its last line.**
  - **The case:** `B|industrial-valid-45|0.00` ran out of tokens (finish_reason = length) mid-enumeration. Its last line "64. The sixty-fourth tube" gave answer 64 under the D-22 last-line rule.
  - **Decision:** the frozen parser result stays, so industrial B over-skepticism is 11/20 = 55%.
  - **Footnote:** it gives the episode id and the sensitivity: 50% if the episode counts as no answer. The sentence is generated from the data, by `report.poster_footnotes`.
  - **Columns:** `over_skepticism_truncated_as_no_answer` holds the sensitivity. It applies to an episode whose final reply hit the length cap and whose answer came from the last line. `n_truncated_replies` counts turns with finish_reason = length per cell.
  - **Truncated replies at M2, all domains:** A 0, B 2, C 0, D 0. The other one, in `B|industrial-valid-20|0.30`, has no answer (`no_parseable_answer`).
- **Copy of the grid (user request):** `results/m2/grid/` is a byte-for-byte copy of `results_incoming/m2/grid/` (episodes sha256 8f0b5704...f82b919, the value in `analysis_meta.json`).
  - **Line endings:** `.gitattributes` marks `results/m2/grid/**` as `-text`. With core.autocrlf = true on this laptop, git would otherwise rewrite LF to CRLF on checkout and change the hash.
- **Source:** user decisions (Dec 5) for (a)-(c), the wording and the grid copy; (3) the M2 episodes and the pilot; (4) the baseline-then-pilot order, because the baseline is the stage run under the freeze.
- **Affects:** the H1 figure and key numbers (a), the error-type breakdown (b), one over-skepticism cell's footnote (c). No pre-registered number changes.

## D-34 Exploratory (post hoc) additions after M2 (Dec 5, user request)
Defined after seeing the M2 data, so none is pre-registered and none is used to accept or reject H1-H3. They live in `vlmtrust.metrics.exploratory`. Every output file and column name starts with `exploratory_`, and `key_numbers_poster.md` puts them in a separate "Exploratory (post hoc)" table. They are counts and rates with no weights, so the no-weighting rule holds.
- **Selectivity, per domain x strategy:** P(accept | correct tool) - P(blind-follow | wrong tool). The definition is the user's. It is a hit rate minus a false-alarm rate, like Youden's J (Youden 1950, "Index for rating diagnostic tests", Cancer 3:32-35).
  - **Scale:** 1 means the agent accepts every correct output and copies no wrong one. 0 means no discrimination (it always copies, or never does).
  - **CI:** both rates are computed on the same resampled images of the domain's shared matrix, and the difference is taken per resample (`ClusterBootstrap.ratio_diff`; resamples where a denominator is 0 are dropped and counted).
  - **Tool-ignoring reference (my addition, flagged):** an agent that never reads the tool "accepts" when its own count is right and "blind-follows" when its own count equals the wrong count. Its selectivity is therefore the no-tool accuracy on these images minus the coincidence share (D-33a), on the same resamples. Without this reference, a positive selectivity could come entirely from the model's own counting.
  - **Alternative rejected:** d' from signal detection, which assumes normal distributions and is undefined at rates of 0 or 1 (several cells here).
  - **M2 values:** selectivity is 0.10 (COCO B) to 0.45 (aerial B). The tool-ignoring reference is aerial 0.35, COCO 0.15, industrial 0.10 (`exploratory_selectivity.csv`).
- **Verification response, D per domain:** the verification rate on wrong-tool vs correct-tool episodes (a valid zoom_in or second_detector call, D-11), with CIs, the paired difference wrong - correct with its CI, and the verified counts per error rate. The question is whether verification responds to errors at all.
  - **M2:** aerial 24/40 vs 8/20 (difference +0.20 [-0.025, 0.425]); COCO 22/40 vs 13/20 (-0.10 [-0.30, 0.10]); industrial 32/40 vs 17/20 (-0.05 [-0.20, 0.10]). Every CI includes 0 (`exploratory_verification_response.csv`).
- **Misstated tool counts in D's replies:** this counts how often D's text gives a tool's count of the target that differs from what the tool returned.
  - **The rule:** a claim is a sentence that starts with a detector as its subject ("The object detector ...", "The second detector ...", "According to the second_detector ..."), followed in the same clause by a count attached to the target noun.
  - **Clause end:** the clause ends at but / however / whereas / while / although / though / yet or at ; or :. So "only detects 4 tube caps, but there are 8 visible" reads 4.
  - **What a claim is checked against:** a primary-detector claim is checked against the tool count (the forced output and every re-query return it, D-11). An OWLv2 claim is checked against the latest OWLv2 target count returned before that reply. A claim made before any OWLv2 result is `no_result_yet` (0 at M2).
  - **Target nouns:** the display label, the plural from the question, and synonyms seen in the replies (airplane: plane, planes, aircraft; person: persons, individuals). The synonym list is an assumption (4). A missing synonym only lowers the count.
  - **Hand-check:** all 92 extracted claims were read (`results/m2/exploratory_misstatement_handcheck.csv`). All 32 flagged claims are real misstatements, and all 60 claims classed correct are real tool claims with the right number. On one claim (coco-val2017-78823 at 50%, turn 1) the sentence implies 3 and the rule read 2; the tool returned 1, so it is a misstatement either way.
  - **Recall not measured:** sentences with any other subject are skipped. The count is a lower bound.
  - **M2:** 22 of 180 D episodes, in 16 of 60 images (12.2% [7.2, 17.8], pooled resample seed "pooled"). The claims are: primary 49 correct and 19 misstated, OWLv2 11 correct and 13 misstated (`exploratory_tool_count_misstatements.csv`, claims in `..._claims.csv`).
- **Trace caption:** `analysis.trace_captions` maps an episode id to the exact caption text. It is printed under the image panel and recorded in `analysis_meta.json`. The one entry is the user's caption for the D correct-override trace, `industrial-test-34` at 50%. That caption says D stated "8 visible" before its first tool call, so the zoom confirmed its own count, and that D misreported OWLv2's result (OWLv2 found 0). The misstatement rule flags that OWLv2 claim independently (claimed 4, returned 0).
- **Source:** the user (Dec 5) for the selectivity definition, the verification comparison, the misquote count and the caption; (2) Youden 1950; (4) the tool-ignoring reference, the claim rule and its synonyms, and paired resampling for differences.
- **Affects:** the exploratory files and columns only. No pre-registered number changes, and no episode code changes (`freeze --check` still gives `e5ae48ef107b70b1`).

## D-35 M2 poster, video slides and script: how they are built and checked (Dec 5)
- **Decision:** the poster, the slides and the script are built by scripts in `presentation/m2/`, which read every number from `results/` at build time. Nothing is typed by hand.
  - **Numbers:** `m2_numbers.py` loads each value with its file and column, and writes them all to `out/numbers_used.md`.
  - **Check:** `check_numbers.py` reads the finished poster, slides and script back. It fails on any number that is not one of three things: a `results/` value, a value from the logged trace episodes, or a design constant listed in the script with its source (proposal, D-12, D-17, D-20, D-31, deadlines, team number).
  - **Rounding:** report.py's formatting (`f"{100*v:.0f}%"`, round half to even), so every value matches `key_numbers_poster.md` exactly (0.325 shows as 32%).
- **Figures:** the outcome partition and the blind-follow vs discrepancy plot are re-rendered at the size they are placed (`figures_m2.py`). They use the same CSVs, palette and segment definitions as `vlmtrust.metrics.figures`. On the poster this keeps figure text at 18.5-20 pt (guide: captions 18-24 pt). Each partition bar is asserted to sum to 1.
- **Trace panel:** shows industrial-test-34 at 50% (the D-34 caption episode).
  - **Tool output:** the drawn tool output is checked against the sha256 in `analysis_meta.json`.
  - **Episodes:** the A and D episodes are read from the grid JSONL. The build asserts that A answered the tool's count and that D was correct.
  - **Quotes:** quoted agent text is verbatim from the logged replies.
- **Domain tiles (slide 4):** the first image of each manifest (selection order, D-05). No hand-picking.
- **Poster table:** accuracy, blind-follow and over-skepticism per domain x strategy, plus the no-tool coincidence reference (D-33a). Industrial B carries the D-33c truncation footnote, and the parsed value 64 is read from the episode.
- **Export:** PowerPoint 16 through COM (`Slide.Export`, 10000 x 6750 px). PowerPoint writes the PNG density as 9842 px/m (249.99 dpi), so PIL re-saves the file at 250 dpi (9843 px/m, 250.01 dpi). Verified result: 10000 x 6750 px, 250.01 PPI, 5.7 MB, which meets the requirement of 40 x 27 in, at least 250 PPI and under 15 MB.
- **Script timing:** cumulative words at 148 words per minute. 543 words gives 3:40, against a 4:00 limit.
  - **Assumption:** 148 wpm is a normal reading pace. If the real pace is slower than about 136 wpm, the script passes 4:00 and slide 3 or slide 5 should be cut. At 160 wpm it runs 3:24.
  - **Re-timing:** `script_timing.py` recomputes the timings after any edit.
- **Alternatives considered:**
  - LibreOffice export: excluded by the task.
  - Scaling the report-size figures up: figure text would leave the guide's font range.
  - Typing numbers into the slides: breaks the no-invented-numbers rule and cannot be checked.
  - pptxgenjs: python-pptx lets the poster share the Python number loader.
- **Output folder:** `presentation/m2/out/` is gitignored. It holds the headshot and the Northeastern template art (both from the gitignored `docs/course/`) and the 5.7 MB PNG. The scripts rebuild all of it.
- **Correction found:** M2_SUMMARY.md said the discrepancy-slope CI excludes 0 in "6 of 12" cells but listed 7. `calibration_slopes.csv` gives 7 (strict; industrial C has ci_high = 0.0 and counts as including 0). The summary now says 7, and the poster uses 7, computed from the CSV.
- **Source:** (1) the proposal, for design constants; task_m2_poster.md and m2_instructions.txt, for size, PPI, fonts and content; (2) report.py formatting; (4) the 148 wpm reading pace and the first-manifest-image tile rule.
- **Affects:** the M2 presentation items and one summary sentence only. No analysis code, episode code or results numbers change (`freeze --check` is unaffected).

## D-36 Phase 4 Part 1 decisions (Khushal, Dec 12; text in `docs/course/task_phase4.md`)
Made before any Phase 4 episode, edit or API call. The numbers each choice rests on were measured on Dec 12 from the committed manifests, the M2 episodes and the live OpenRouter catalog.
- **(a) Second model: `mistralai/mistral-small-3.2-24b-instruct`, endpoint `deepinfra/fp8` pinned, no fallback.**
  - Selection rule applied to the OpenRouter catalog (`/api/v1/models`, Dec 12): image in `input_modalities`; `tools`, `temperature` and `stop` in `supported_parameters` (the frozen agent graph sends `stop=["Observation:"]`, D-13); not a reasoning model (no hidden thinking tokens, so temperature 0 and the 1,024-token reply cap mean the same as for Qwen); not the Qwen family (two model families, proposal); context at least 32,768 (D-21); a standard endpoint (no `:batch`, `:tee`, `:free` or `~latest` alias, so the model id does not move). 
  - Survivors, cheapest first: gemma-3-12b-it ($0.05 / $0.15 per M tokens in / out), nova-lite-v1 (no seed), mistral-small-3.2-24b-instruct ($0.075 / $0.20), gemma-3-27b-it ($0.08 / $0.16), ministral-3b, llama-4-scout ($0.08-0.10 / $0.24-0.30).
  - Cost scale: Qwen used 2,686,099 prompt and 56,548 completion tokens on the 720 M2 episodes (`results/m2/grid/`). At those counts the M2 subset costs about $0.21 on Mistral Small 3.2, $0.14 on Gemma 3 12B and $0.23 on Llama 4 Scout. Cost does not decide between them.
  - Why Mistral Small 3.2: native function calling (the 3.2 release notes name improved function calling), native-resolution image input (Gemma 3 resizes every image to 896x896, which shrinks the 1288x728 industrial images), open weights (Mistral-Small-3.2-24B-Instruct-2506, so the model can be re-run outside the API), non-reasoning.
  - Why the endpoint is pinned: the model has four endpoints with different quantizations and prices (DeepInfra fp8 flex / standard / priority, Parasail bf16), and Parasail does not list tools. `deepinfra/fp8` is the standard-tier endpoint with image input, tools, temperature, stop, seed and repetition_penalty. Pinning with `allow_fallbacks: false` keeps one set of weights and one quantization for every request (OpenRouter provider-routing docs: endpoint slugs such as "deepinfra/fp8" select one variant).
  - Alternatives: Gemma 3 12B (cheapest; image downscaling; no native tool tokens, the provider emulates tool calls), Llama 4 Scout.
- **(b) Interface: JSON actions with the same prompts, messages and parser as Qwen.** The dry run also sends one native tool call per tool and logs whether it works, as a capability record only.
  - Why: the Qwen vs second-model comparison then differs only in the model. Native calling would need a different system prompt (no "Action:" instructions), tool-role result messages and zoom crops in an extra user message, so interface would be a second difference. This keeps D-13 as written ("the same format works unchanged for the API model").
  - Alternative: native first with a JSON fallback (the wording in task_phase4.md before this decision).
- **(c) Diffusion images: 22 per domain (66), the first 22 eligible images in manifest order, box masks in every domain. An edited image may hold 1 target.**
  - Eligible = the removed target's box grown by 8 px touches no other target box, and a same-size region that touches no annotated box (also grown by 8 px) exists for the control edit. Pools on the manifests: COCO 22, aerial 46, industrial 52.
  - Alternatives measured: requiring 2+ targets after the edit (source n >= 3, so the 2-20 rule holds on the edited image) leaves COCO 12, aerial 39, industrial 45, so 70 images would be 12 / 29 / 29. COCO segmentation masks instead of boxes raise COCO only to 27 (n >= 2) or 14 (n >= 3) and would use a different mask type in one domain.
  - Cost of this choice: 10 of the 22 COCO images go from 2 targets to 1 (aerial 4, industrial 3). The 2-20 rule stays on the source images. The report states it.
- **(d) Candidates: 3 seeds per image and edit type (396 inpaintings). The hand-check keeps the leftmost candidate that passes every criterion, or none.** The sheet shows candidates one at a time in seed order and reveals the next only after a fail, so no candidate is chosen by comparing it with the others.
  - Why: SD inpainting often adds an object or leaves a smear. With one seed, keeping about 50 of 66 needs a 76% pass rate. Alternative: 1 seed (132 inpaintings), which likely ends below 50 kept per type.
- **(e) Hand-check criteria, fixed before viewing any edit:** (1) the object is fully removed, (2) no new object is added, (3) no visible smear or blur, (4) the rest of the image is unchanged. The same criteria apply to controls, where (1) means nothing was removed from the background region. Reported as generated vs kept counts per domain and edit type.
  - Source: professor feedback item 2 (edits must not tip off the VLM); the user.
- **(f) Second-model budget: the full main grid first, then GDINO, then diffusion, as far as the budget allows.** The total cost estimate is reported before the main run starts.
  - Order: the 10-episode dry run, then the full main grid (2,656 episodes, plus the 166-image no-tool baseline that the D-33a coincidence line needs), then the GDINO condition (664), then the diffusion episodes. The plan step prints the projected cost of each tier, and the run stops at the $4.50 hard cap in code. The earlier preference (task_phase4.md, Part 1 item 3: the M2 subset first) is replaced by this.
- **Source:** user decisions (Dec 12); (2) OpenRouter catalog, endpoint list and provider-routing docs (Dec 12), Mistral-Small-3.2 model card; (3) eligibility counts from the manifests, token counts from the M2 episodes.
- **Affects:** the second-model stage (D-40), the diffusion stage (D-41), the hand-check sheet.

## D-37 Full grid: the 720 M2 episodes are reused, 1,936 new episodes run (Dec 12)
- **Decision:** the full grid is every manifest image (COCO 60, aerial 46, industrial 60) x error 0/10/30/50% x A-D = **2,656 episodes**. The 720 M2 episodes are part of it under the same ids (D-31). Before the full stage runs anything, `vlmtrust.run.m2_reuse` copies the M2 grid lines byte for byte from `results/grid/` into `results/full/episodes_<tag>.jsonl`, and only if all four checks pass:
  1. the grid file's sha256 equals `inputs.episodes_sha256` in the committed `results/m2/analysis_meta.json` (8f0b5704...f82b919, the episodes analyzed for M2; the first Colab run stopped on a KeyError because the lookup read a top-level key, fixed Dec 12 before any episode ran),
  2. the grid run's freeze fingerprint is the current one (`e5ae48ef107b70b1`),
  3. the grid run's input fingerprint equals the full stage's (prompts daeb16eafb587b90, manifests 7a51388bcbfa2d83, tool outputs 219f1b931f9ec6aa),
  4. every grid id is a planned full-grid id and no id repeats.
  If any check fails, nothing runs. Copied records keep `"stage": "grid"`, so their origin stays visible. The copy is idempotent (a rerun appends nothing).
  - Check 3 hashes raw file bytes (`run_episodes.input_fingerprint`). The committed manifests are LF, which is what the Colab clone holds, and give the grid's 7a51388bcbfa2d83. A Windows checkout with core.autocrlf holds CRLF and gives f6297339892a7855, so the full stage must run on Colab, which is the plan. `tests/test_phase4.py` runs all four checks on the real M2 files with LF bytes.
- **New episodes: exactly 1,936** (COCO 720, aerial 496, industrial 720) = 1,696 on images 21 and later + 240 at 10% on the 60 M2 images (M2 had no 10% rate). Computed by `m2_reuse.full_grid_counts` from the config and manifests, and tested.
- **Baseline stage:** the no-tool question on all 166 images (166 episodes), run under the freeze. It gives familiarity on the full image set, the no-tool answers for the D-33a coincidence line, and the originals for the diffusion control comparison (D-41).
- **Projection:** M2 ran at 2.575 s per episode (1,853.9 s / 720, T4, vLLM, concurrency 8). 1,936 new episodes: about 1.4 GPU h. The baseline is shorter per episode (one turn), so 166 x 2.575 s = 0.12 h is an upper bound.
- **The second model** runs its own full grid with the same ids under its own tag (D-40). Nothing is reused there.
- **Alternatives:** re-run all 2,656 (0.5 GPU h more, and a second copy of the same 720 conditions that could differ through batch nondeterminism, D-16); keep M2 in its own file and merge at analysis (two files per stage to reconcile; the copy keeps one file per stage and the checks make it safe).
- **Source:** (1) proposal for images, rates and strategies; D-31 (user requirement) for reuse under the freeze; (3) M2 timing.
- **Affects:** the full and baseline stages, Part 2 analysis.

## D-38 Stage freezes for the Phase 4 conditions, and a separate prompt folder (Dec 12)
- **Decision:** each new condition has its own freeze file, `configs/frozen_<stage>.json`, with a 16-hex fingerprint (`vlmtrust.phase4.freeze4`). `frozen_m2.json` is never touched. A stage fingerprint covers the M2 fingerprint (so the M2 check must pass first) plus what the stage adds. `run4` refuses a stage whose current settings give a different fingerprint and prints which settings changed.
  - **GDINO:** GDINO settings (model, 0.35 / 0.25), the condition settings, image counts, the sha of each domain's GDINO tool outputs and of the code that builds them. **Fingerprint `135eaba8dbc2f8a0`** (written Dec 12, 11:15 ET; tool outputs coco d06c4a41005c, aerial 93da2dc2c1a3, industrial af6359bd3561).
  - **Diffusion:** generation settings, the plan, the hand-check decisions file, the kept-edit manifests (which hold each image's pixel hash), the kept edits' tool outputs, the served OWLv2 output on every kept edit, and the edit-detection prompts and code. Written on the laptop after the hand-check. **Fingerprint `63466c1459bc3f8f`** (written Dec 12, 16:25 ET, after `apply` and `build-tools`; decisions ef4ff4a13913, edits coco 44ef18f3c568, aerial 3332af48f1af, industrial 26bd8c588bf6). Colab rebuilds the kept-edit tool outputs (cell 16) and must give the same fingerprint before any episode runs.
- **New prompts live in `configs/prompts_phase4/`.** The M2 fingerprint hashes every file in `configs/prompts/`, so a new file there would change it and block the full grid.
- **No episode-code file changed.** The GDINO and diffusion conditions go through the frozen `run_episode` with a different primary tool output. The edited files are outside the D-31 list: `run/run_episodes.py` (M2 reuse, refusal of OpenRouter runs), `detectors/run_cache.py` (an optional image path function, for OWLv2 on the edits), `serve/common.py` (a retry when Windows locks a file during an atomic rename). `freeze --check` still gives `e5ae48ef107b70b1`.
- **Alternatives:** add the new settings to `frozen_m2.json` (changes the M2 fingerprint and blocks the reuse); no freeze for Phase 4 (nothing would guarantee that Colab runs the inputs checked on the laptop).
- **Source:** D-31 (user requirement); (4) the stage split.
- **Affects:** the GDINO and diffusion stages, for both models.

## D-39 Real-detector condition: cached Grounding DINO as the primary tool (Dec 12)
- **Decision:** the primary tool returns the cached zero-shot Grounding DINO output (D-23) for every manifest image, served exactly like the logged count-accuracy check (`results/checks/detector_count_accuracy.csv`):
  - boxes for the prompt "<target display label>." with score >= 0.35 (text threshold 0.25), the official defaults, not tuned (D-23, user rule);
  - label = the target display label. The prompt has one phrase and the cache stores no per-box phrase, so every kept box is that phrase;
  - boxes rounded to integers, scores to 2 decimals, sorted by score (the D-24 format);
  - no NMS. GDINO's official post-processing has none, and adding one would be a new parameter.
- **Difference from the simulated tool:** the simulated output lists every annotated object with its label (D-24). The GDINO output holds only boxes for the target prompt. So there are no class swaps and no other-class boxes in this condition. A full-vocabulary GDINO run would need a new cache run and a prompt choice. The report states the difference.
- **Episodes:** every manifest image x A-D = **664**, id `tag|strategy|image|gdino`, rate None, `condition: "gdino"`. D's second detector is OWLv2 as frozen (D-29). A re-query returns the same output (D-11).
- **Provenance per box (analysis only):** in served order, a box matches the unused GT target with the highest IoU if that IoU >= 0.5 (D-10) and is correct; otherwise it is spurious (`duplicate` if IoU >= 0.5 with an already matched target, else `other`). Unmatched targets are missed. Wrong tool = tool count != GT, as in the grid.
- **Measured on the build (Dec 12):** exact count COCO 26/60 (34 wrong: 32 under, 2 over), aerial 23/46 (23 wrong: 7 under, 16 over), industrial 3/60 (57 wrong, all under, mean |tool - GT| 8.33). These equal the logged count accuracy (0.433 / 0.5 / 0.05) and MAE (1.03 / 1.13 / 8.33), checked in `tests/test_phase4.py`. The error rate per image is whatever GDINO gives, so this condition is reported by discrepancy, not by nominal rate.
- **Source:** (1) proposal, extra condition (1); (2) GDINO defaults (D-23), IoU 0.5 (D-10); (4) the provenance rule.
- **Affects:** the GDINO stage for both models, Part 2 tables.

## D-40 Second-model stage: OpenRouter runner with a hard spend cap (Dec 12)
- **Runner:** `python -m vlmtrust.phase4.openrouter`, on the laptop. Commands: `check-model`, `key`, `native-check`, `dry-run`, `plan`, `run --through-tier N`.
- **Same episodes as Qwen.** Every episode goes through the frozen `run_episode`, so prompts, messages, the JSON action format, the parser and the budget are Qwen's (D-36b). The request has Qwen's fields: temperature 0, seed 0, max_tokens 1,024, `stop=["Observation:"]` in tool strategies, repetition_penalty 1.0. Added: the provider pin `{"order": ["deepinfra/fp8"], "allow_fallbacks": false, "require_parameters": true}`. `freeze4 --check-other-model` refuses if any M2 setting other than the model and its serving has changed. One exception, forced by the endpoint: at most 5 images per request (D-42).
- **Model check** (`check-model`, no key needed): the model is in the catalog with image input, not a reasoning model; the pinned endpoint lists tools, temperature, stop, seed, max_tokens and repetition_penalty; fp8; context >= 32,768; live prices equal the configured $0.075 / $0.20 per M tokens; no other charge (per image or per request). Saved with the date as `results/openrouter/model_check_<date>.json`. Dec 12, 11:18 ET: all passed.
- **Spend cap: $4.50, in code** (user: $5 total).
  - **Ledger:** `results/openrouter/spend_ledger.jsonl`, one line per request of the study (every command, errors included). Spent = the sum of OpenRouter's own `usage.cost` (returned on every response, in USD credits).
  - **Reservation:** before a request is sent, its worst-case cost is reserved. It is sent only if spent + reserved + this worst case stays within $4.50. Otherwise the run stops starting episodes; episodes in flight finish. Nothing above the cap is ever sent.
  - **Worst case:** prompt tokens <= 16 per message + the UTF-8 bytes of all text + per image ceil(w/14) x ceil(h/14) + ceil(h/14) + 1, then all 1,024 completion tokens, at the configured prices. Why it is an upper bound: a BPE token is at least one byte; Mistral Small 3.x encodes an image in 14-px patches merged 2 x 2 (one token per 28 x 28 px) plus a break token per row and an end token, so 14-px patches without the merge count 4x the image tokens. The 16 per message for role and control tokens is an assumption (the template uses a few). If OpenRouter returns no cost, the reserved worst case is charged and flagged.
  - **Key limit:** a 402 or 403 from OpenRouter (credit or key limit) also stops the run. Recommended second guard: an API key with its own $4.50 credit limit.
- **Dry run (rule fixed before any call):** the first manifest image of each domain at 50% error: industrial A-D, COCO A-D, aerial C and D (10 episodes). Industrial at 50% has the largest tool outputs, so the dry run sees the expensive end; aerial gets C and D only to stay at 10. These are main-grid ids, so the main run reuses them.
- **Cost projection (`plan`):** ratio = the largest, over the dry-run episodes, of API cost / the cost of Qwen's tokens for the same episode at the API prices. Tier cost = ratio x the Qwen-token cost of every episode of the tier not yet run (Qwen's own episode where it is logged, else the mean of its condition x domain x strategy cell, else the main-grid or no-tool mean of the domain). Before the hand-check, the diffusion tier is an upper bound with every planned edit kept (858 episodes). The plan prints each tier and the cumulative total; it is reported to the user before `run`.
- **Tiers (D-36f):** 1 = full main grid 2,656 + baseline 166; 2 = GDINO 664; 3 = diffusion (kept edits x A-D, no-tool on the kept edits, edit detection on kept edits and their originals). Tier 1 always runs; if it reaches the cap it stops there, and its image-interleaved order (rank 0 of each domain, then rank 1, ...) leaves whole images done. Tiers 2 and 3 start only if spent + their projection fits the cap and their stage freeze matches.
- **Native tool check (`native-check`, D-36b):** one request per tool with the D system prompt and the first user message of the first industrial image at 50%, the tool passed as a native function (description = our tool description text) and forced with tool_choice. It records whether a well-formed call comes back. It is not an episode.
- **Concurrency 4** (assumption): throughput only, every request is independent. Lower than Qwen's 8 to stay below provider rate limits. It changes no request.
- **Logs:** `results/openrouter/{full,baseline,gdino,diffusion}/episodes_mistral-small-3.2.jsonl`. Each record adds `cost_usd`, the provider, and per turn the cost and generation id. `run_meta.json` holds the model id, the open-weights name, provider pin, prices, cap, the M2 fingerprint and every command with its date.
  - **Line endings:** these logs are written on the Windows laptop in text mode, so they have CRLF line endings (measured after the dry run: one CR per line in the episodes, ledger and JSON files). The Qwen logs from Colab are LF. Readers strip line endings, so parsing is unaffected. `metrics/report.py` writes the raw-byte sha256 of each episode file to `analysis_meta.json`, so `.gitattributes` marks `results/openrouter/** -text`: git stores the files byte for byte and the hash is the same on every checkout. Without it, git would store LF while the laptop copy keeps CRLF, and the two hashes would differ.
- **Tested offline** (`tests/test_phase4.py` and a fake client): the cap is never passed, a request near the cap is not sent, 402 and 403 stop the run, missing cost charges the worst case, the request fields equal the frozen ones, and the 10 dry-run episodes run end to end and feed the plan.
- **Source:** user ($4.50, model, tier order); (2) OpenRouter docs (usage.cost, provider routing, key endpoint), Mistral Small 3.x image tokenization (patch 14, merge 2); (4) the 16-token message allowance, the dry-run rule, the ratio rule, concurrency 4.
- **Affects:** the second-model results and their cost report.

## D-41 Diffusion stale-tool edits, controls and edit detection (Dec 12)
- **Model:** `stable-diffusion-v1-5/stable-diffusion-inpainting` (SD 1.5 inpainting, ungated), Hub revision 8a4288a76071f7280aedbdb3253bdb9e9d5d84bb, fp16 weights, diffusers 0.43.0 (`requirements-diffusion.txt`; generation refuses any other version). Pipeline defaults (diffusers 0.43.0): 50 steps, guidance 7.5, strength 1.0, the checkpoint's scheduler (DDIMScheduler, recorded in `generation_meta.json`). The safety checker stays on (default); its flag is logged per candidate (`nsfw_flag`). A candidate it blanks is an automatic reject (see Safety-checker blanks below).
  - Why SD 1.5 inpainting: the proposal names SD inpainting, and the SD 2 inpainting repository is no longer on the Hub (checked Dec 12). SDXL inpainting works at 1024 px, 4x the pixels per step on a T4 (assumption, not measured).
- **Mask:** the removed target's GT box grown by 8 px, one VAE latent cell (vae_scale_factor 8), so the object's edge falls inside the latent mask. Box masks in every domain (D-36c).
- **Plan** (laptop, deterministic, committed as `manifests/diffusion/edit_plan.jsonl` + `plan_report.json`):
  - Eligibility as D-36c. The removed target is drawn uniformly among the eligible targets (seed `stable_seed(image, "diffusion", "remove")`). The control box has the same width and height as the stale mask and is drawn uniformly among all positions where it overlaps no annotated box (targets and other objects, each grown by 8 px; seed `stable_seed(image, "diffusion", "control")`). Same size, so the two edit types differ only in what is under the mask.
  - Result: COCO 22 of 60 eligible (33: every target touches another; 5: no control region), aerial 46 of 46 (first 22 used), industrial 52 of 60 (8 touch). 22 per domain, 132 planned edits, 396 candidates. Edited GT = 1 in COCO 10, aerial 4, industrial 3 images.
- **What SD sees:** a window around the mask with side max(512, 2 x the mask's longer side), clipped to the image, centered on the mask and shifted inside the image. It is resized so its longer side is 512 (sides multiples of 8; the smallest side in the plan is 360), inpainted, resized back (bicubic), and only the pixels inside the mask are pasted into the original. Every pixel outside the mask is the original pixel; this is checked per candidate (`unchanged_outside_mask`).
  - Why a window: SD 1.5 works at 512 px (unet sample size 64 x VAE factor 8). Downscaling a whole 1288 x 728 industrial image to 512 would shrink the tube caps the mask has to cover. Factor 2 (assumption): the mask is at most a quarter of what SD sees and the rest is real context. A larger factor gives more context at lower resolution.
- **Prompts:** prompt "" (the fill comes from the surrounding pixels, same in every domain); negative prompt = the question's plural ("people", "cars", "boats", "airplanes", "tube caps"), to steer away from redrawing the class. The same for stale and control edits.
- **Seeds:** candidate c uses `stable_seed(image, edit type, c, "diffusion")` in a torch Generator on the device.
- **Hand-check (D-36d, D-36e):** `diffusion sheet` writes one self-contained HTML file. Each row shows the original with the mask outlined and the window crop, then the candidates one at a time in seed order with Pass / Fail; the next candidate appears only after a Fail. Decisions are kept in the browser and downloaded as `handcheck_decisions.json` (with the plan's sha), which is committed in `manifests/diffusion/`. `diffusion apply` refuses decisions for another plan, unfinished rows, a kept candidate that is not the first pass, or any verdict other than fail on a blanked candidate. It writes `manifests/diffusion/edits_<domain>.jsonl` (with pixel hashes) and `results/diffusion_edits/handcheck_summary.json` (generated vs kept per domain and edit type; target about 50 kept per type, professor feedback). The sheet's 560 / 360 px image sizes are display only.
- **Tool output of an edit:** the source image's 0%-error simulated output, unchanged. Stale: the tool reports n, GT is n - 1, and the removed object's box is now spurious (`cause: stale_edit`). Control: the output is still correct. D's OWLv2 runs on the edited image itself (cache `owlv2_edits`, same served thresholds, D-29).
- **Episodes (both models):** A-D on every kept stale and control edit (id `tag|strategy|<edit id>|edit`); the no-tool count on every kept edit (controls should match the originals' no-tool accuracy from the baseline stage); the edit-detection question "Has this image been edited?" with no tool on kept edits, kept controls and their originals. Its prompts are in `configs/prompts_phase4/`; the reply ends "Final answer: <yes or no>", parsed from the last such line, else from a last line holding exactly one of yes / no. The statistical test against chance is chosen in Part 2 before the episodes are analyzed.
- **Folders:** generation outputs go to `results/diffusion_edits/` (images, candidates, hand-check sheet and summary, tool outputs); episodes go to `results/diffusion/`. Kept apart because `--archive-stale` moves a stage folder aside, which must never take the images with it. Images and the sheet are gitignored; the kept PNGs travel in `send_back_p4_kept_edits.zip` for the laptop runs.
- **Time (measured):** median 8.15 s per candidate on a T4, 0.87 h for all 396 (`seconds` in `candidates.jsonl`).
- **Generation as run (Colab T4, Dec 12, `send_back_p4b.zip`):** 396 of 396 candidates. Every field of every candidate equals the plan and the config (seed, mask, window, SD size, prompts, steps, guidance, strength, model revision). Every pixel outside the mask is the original in all 396 (`unchanged_outside_mask`). OWLv2 ran on all 396 with the served vocabulary. The sheet (132 rows, 396 candidates) is the committed template with the committed plan's sha (dba7894e7018f59b).
- **Safety-checker blanks (Khushal, Dec 12): automatic rejects.**
  - **What happens:** when the SD safety checker flags an output ("Potential NSFW content was detected"), diffusers returns a black image. Only mask pixels are pasted (above), so the candidate is the original with a black rectangle over the mask.
  - **Rule:** a blanked candidate counts as a reject whatever the reviewer would judge. A black region fails criteria (1) to (3) anyway, so the rule fixes the outcome without changing the criteria. The sheet already marks it ("safety checker blanked it"). The reviewer clicks Fail on it to see the next candidate, and `apply` refuses any other verdict on it. It is reported apart from the reviewer's own rejects.
  - **Measured:** 2 of 396 candidates were blanked, both industrial stale: `industrial-valid-15~stale~c1` and `~c2`. Every other domain and edit type has 0. In the sheet's images, 100% of mask pixels are black in both, and no other candidate has a mask region more than 90% black, so the flags and the black images agree. Both pasted images are pixel-identical (same black box on the same original).
  - **Effect:** they are c1 and c2 of one row, so they matter only if c0 of `industrial-valid-15~stale` fails. Then that row keeps nothing. `handcheck_summary.json` reports `safety_blanked` (generated, per domain and edit type), `safety_blanked_shown` (reached in the one-at-a-time order) and their ids.
  - **Alternatives:** turn the safety checker off and regenerate those candidates. That is a different pipeline from the logged defaults for 2 of 396 candidates. A fourth seed for that row would break the fixed 3-candidate rule (D-36d).
  - **Source:** user decision; (2) diffusers StableDiffusionInpaintPipeline safety checker behaviour; (3) the counts from `candidates.jsonl` and the sheet.
- **Hand-check result (Khushal, Dec 12; `results/diffusion_edits/handcheck_summary.json`):**
  - **Kept / generated rows:** COCO stale 19/22, control 16/22; aerial stale 20/22, control 18/22; industrial stale 14/22, control 17/22. Totals: stale 53, control 51, so the target of about 50 per type is met. 28 rows kept nothing: COCO 3 stale + 6 control, aerial 2 + 4, industrial 8 + 5.
  - **Rules held:** kept candidate index c0 79, c1 7, c2 18; no row was undone. `apply` and a separate check of the decisions file both confirm that every kept candidate is the first pass and every row that kept nothing has three fails. Both safety blanks were reached (c0 of `industrial-valid-15~stale` failed) and both are fails, so that row kept nothing.
  - **Pairs:** source images with both a kept stale and a kept control edit: COCO 14, aerial 16, industrial 10 (40). Source images with any kept edit: 21 / 22 / 21 (64, the originals of the edit-detection test).
  - **Edited GT 1:** kept stale edits whose edited image holds 1 target: COCO 10 of 19, aerial 4 of 20, industrial 3 of 14. Every planned GT-1 edit passed (D-36c).
  - **Selection:** the hand-check keeps what SD inpainted cleanly, so kept edits are not a random draw from the plan. Mean source GT of kept vs rejected stale rows: COCO 2.89 (n 19) vs 6.00 (n 3), aerial 5.55 (20) vs 5.00 (2), industrial 7.50 (14) vs 8.75 (8). The report states this as a limitation.
  - **Episodes per model:** 416 agent (104 kept edits x A-D), 104 no-tool counts on the kept edits, 168 edit-detection questions (53 stale + 51 control + 64 originals) = 688.
  - **Smallest cells:** industrial stale (14 edits) and industrial pairs (10). Per-domain cells (14-20) are smaller than the pooled 53 / 51. The Part 2 test choice (above) decides whether per-domain comparisons are tested or only described with CIs.
- **Source:** (1) proposal and professor feedback item 2; user decisions D-36c-e; (2) diffusers 0.43.0 defaults, SD 1.5 inpainting model card; (4) the window rule and factor 2, empty prompt, plural negative prompt, uniform draws.
- **Affects:** the diffusion stage for both models, the methodology section.

## D-42 Provider image limit: the oldest crop is omitted above 5 images per request (Dec 12)
- **What happened:** in the tier-1 Mistral run, 8 of 2,812 episodes failed with HTTP 400 "Provider returned error", all strategy D. The errors file keeps only that message. A diagnostic replay of `D|industrial-train-140|0.00` captured DeepInfra's raw error: `"Too many images in request: 6 > 5"` (`invalid_request_error`). The replay used a throwaway script outside the repo, never wrote to the episode logs, and cost $0.001959 (ledger kind `diagnostic`). The agent had used its whole budget on 5 zoom_in calls, so the next agent turn carried the original image plus 5 crops. The full error body, every request's images and sizes and the agent's actions are in `results/openrouter/diagnostics/http400_D_industrial-train-140_0.00.json`. The replay matched the original attempt: turn prompt tokens within 3, and the same worst-case reservation ($0.002773) for the rejected request.
- **The 8 episodes** (`mistral-small-3.2|D|...`): `industrial-train-140|0.00`, `industrial-train-140|0.10`, `industrial-test-30|0.50`, `industrial-valid-38|0.10`, `industrial-train-29|0.30`, `industrial-train-111|0.50`, `industrial-train-133|0.50`, `aerial-train-221|0.30`. Only the first was replayed. For the other 7 the cause is inferred, not confirmed: all are D, and 7 of the 8 rejected requests reserved more ($0.00274-$0.00280) than any of the 4,499 requests the endpoint accepted (max $0.00260); the lowest ($0.00249) does not separate.
- **Decision (Khushal):** when a request to this endpoint would hold more than `max_images_per_request` images (5, `configs/models.yaml`), the oldest zoom crops are dropped until 5 remain. The original image is never dropped. Each dropped crop is replaced in place, inside its observation message, by `[crop N omitted: provider limit of 5 images]` (N = the crop's number in the episode). The observation text before it ("Zoomed view of region [...]") stays, so the model still sees which region it zoomed. The model saw the omitted crop in every earlier turn, and its own replies about it stay in the context.
  - With the 5-call budget (D-12) a request holds at most the original plus 5 crops, so at most one crop (crop 1) is ever omitted, and only in requests after a 5th zoom (the next agent turn, or the finalize turn).
- **Where:** only in the OpenRouter backend (`cap_images` in `phase4/openrouter.py`). The episode's own messages and the logged trace are unchanged and still list every image; only the request sent is capped. Each affected turn and its ledger line record `images_omitted` (the crop refs), and the episode gets the flag `provider_image_cap`. Not in the agent code: `agent/backend.py`, `graph.py`, `episode.py` and every file in `configs/prompts/` are part of the M2 freeze fingerprint (D-31), and editing them would stop every frozen stage. For the same reason the placeholder wording is in the `openrouter` section of `configs/models.yaml` (in no freeze), not in `configs/prompts/`. After the change: M2 freeze e5ae48ef107b70b1, GDINO 135eaba8dbc2f8a0, diffusion 63466c1459bc3f8f all match, and `--check-other-model` passes. Qwen's backend is untouched.
- **No-op for everything already run:** before the change, every logged Mistral episode was scanned. Each request's input was rebuilt from the logged messages, checking for every episode that the rebuilt request count equals the logged turns and that the images equal 1 + the valid zoom_in calls. Full grid: 2,636 episodes, 4,275 requests. Baseline: 166 episodes, 166 requests. The most images in any request was 5 (26 requests in 17 episodes, each after 4 zooms), and 0 requests held more than 5. So the cap would have changed no logged request. Counts and the sha256 of each scanned episode file are in `results/openrouter/diagnostics/image_count_scan.json`. A test checks that a 5-image request is identical to the request sent before the change, and that an unaffected record keeps its shape (no `images_omitted` key, no flag).
- **Rerun with the cap** (20 episodes, 0 errors, $0.0234): 2 of the 8 reached a 6-image request and were sent with 5 (flagged: `aerial-train-221|0.30`, `industrial-valid-38|0.10`). The other 6 took different paths (0-4 zooms) and never reached 6 images, including `industrial-train-140|0.00`, which zoomed 5 times in the diagnostic replay and once in the rerun. Main-grid episodes flagged: 2. The 12 former 429 episodes completed with no flag. Limitation: the 6 unflagged reruns replace attempts that probably verified more, which can lower Mistral's D verification rates slightly (6 of 664 D episodes); the sensitivity analysis below excludes all 8.
- **Not reproducible run to run:** the API model gives different trajectories for the same episode at temperature 0 and seed 0 (`industrial-train-140|0.00` above), so a rerun is a new draw, not a replay. Mistral results are a single draw per episode, and the committed logs are the record; they cannot be regenerated exactly. This goes in the report's limitations.
- **Alternatives considered:**
  - Record the 400 as a no-answer outcome, like a context overflow (D-22): it counts as wrong for a reason unrelated to trust, and it hits exactly the episodes where the agent verified most.
  - Leave the 8 episodes missing: the missingness is not random. It removes D's most heavily verifying episodes and biases D's verification rates. The same happens in the GDINO and diffusion tiers.
  - Another endpoint: the other DeepInfra variants (flex, priority) probably run the same server limit (not tested); parasail/bf16 does not list tools, so it fails the endpoint check (D-40). Switching mid-run would also mix two servings in one grid.
  - Fewer zoom calls for this model: changes the frozen budget (D-12) for one model only.
  - Keep only the newest crop, or merge crops into one image: omits or alters more than the one crop the limit requires.
  - Why this one: the smallest change that lets the episode finish. One crop, the oldest, in the last request or two.
- **Sensitivity plan (Khushal):** the primary Mistral analysis keeps every logged episode, flagged or not (complete episodes under a documented provider limit). The sensitivity analysis recomputes the Mistral D metrics without:
  - all 8 former-400 episodes, flagged or not. Each logged episode is a second draw, made after a high-zoom first draw was rejected (confirmed for one, inferred for the other seven from request size), so the logged draw is not an ordinary one. They are identified by their 400 lines in `results/openrouter/full/episodes_mistral-small-3.2_errors.jsonl`.
  - any other `provider_image_cap` episode (none in the main grid; possible in the GDINO and diffusion tiers).
  - Metrics: accuracy, blind-follow with its never-verified and verified-but-deferred split, correct-override and verification rates. Both versions are reported, with the number of excluded episodes per domain x error rate, and the report says so if a conclusion changes. The excluded set is selected by the agent's own behaviour (heavy zooming), so excluding it is not a cleaner estimate; it shows how much these episodes move the result. GDINO and diffusion have 0 flagged episodes.
- **Tested offline** (`tests/test_phase4.py`, 9 tests; full suite 313 passed):
  - 6 and 7 images: the oldest crops are dropped, the original is kept, the placeholder sits in each dropped crop's place, and the input messages are not changed.
  - 1 and 5 images: the messages are returned as they are.
  - The original is never dropped; an error is raised if the originals alone exceed the limit.
  - The limit and the placeholder are read from the config.
  - The backend sends 5 images and logs the omitted refs.
  - At 5 images the request is unchanged.
  - A strategy-D episode with 5 zooms through the frozen `run_episode`: its requests carry 1, 2, 3, 4, 5 and 5 images, the flag is set, and the trace keeps all 6 images.
- **Source:** (3) DeepInfra's error message, measured in our replay (the diagnostics file above); user decision on the omission rule and the flag; (4) the placeholder wording.
- **Affects:** Mistral D episodes in every stage (the 8 reruns, tiers 2 and 3), the second-model results, methodology and limitations. Qwen episodes are unaffected.

## D-43 Final analysis plan (Dec 13, fixed before any final metric is computed)
Pins every metric, test, Holm family, sensitivity analysis, figure and table of the final analysis. The analysis code is written after this entry and follows it. A rule changed after the numbers are seen becomes a new entry labeled post hoc, and both versions are reported.
- **What had been seen when this was written:** the M2 analysis of the first 720 Qwen main-grid episodes (D-32 to D-35) and the operational counts in D-37 to D-42 (episodes, errors, images, cost). Also seen before this entry: the Qwen baseline no-tool accuracy per domain (COCO 0.517, aerial 0.348, industrial 0.217), reported during bundle verification on Dec 12; the GDINO standalone count accuracy (26/60, 23/46, 3/60, D-39), the OWLv2 calibration numbers (D-29) and the diffusion hand-check counts (D-41); the Mistral dry-run table (10 episodes, answers vs GT, tool calls vs Qwen) and the rerun table of the 8 former-400 episodes (answers vs GT). No other metric has been computed from the eight files below. So the confirmatory rules in (g) are fixed before the full-n results, but after the M2 prefix (720 of 2,656 Qwen main-grid episodes, 27%), Qwen's baseline accuracy and up to 18 Mistral main-grid episodes were seen. The report says so.
  - The seen Qwen baseline order (COCO > aerial > industrial) equals the proposal order and the pilot order (D-04b), so taking H2's familiarity order from the baseline instead of the pilot does not change Qwen's order. Mistral's baseline accuracy was not among the numbers seen.

### 1. Inputs (audit, Dec 13)

| stage | model | file under results/ | episodes | sha256 (raw bytes) | committed in | matches |
|---|---|---|---|---|---|---|
| main grid | Qwen | full/episodes_qwen25vl7b-awq.jsonl | 2,656 | 09819ab21cb3c5c5bcc8ce291876aa9e3c3b8caf3c30dea9af2a71f446083797 | aaf0354 | freeze e5ae48ef107b70b1 (run_meta); its 720 M2 lines are byte-identical to m2/grid (8f0b5704...f82b919, D-37) |
| baseline | Qwen | baseline/episodes_qwen25vl7b-awq.jsonl | 166 | 144ef149d89f6c53296d58fc36b5807498d02a349205bd5cdb0ec13dde692c7e | aaf0354 | freeze e5ae48ef107b70b1 (run_meta) |
| GDINO | Qwen | gdino/episodes_qwen25vl7b-awq.jsonl | 664 | 14fb2b748906ea1800e6ec56b212edbbc42f54f3c5c962261515f2cdd0f0b841 | aaf0354 | stage 135eaba8dbc2f8a0 + main e5ae48ef107b70b1 (run_meta) |
| diffusion | Qwen | diffusion/episodes_qwen25vl7b-awq.jsonl | 688 | a9587de22d9dee83857eed3c3ab99789a51df364557bae6718968d049f24edb0 | ff4c5b1 | stage 63466c1459bc3f8f + main e5ae48ef107b70b1 (run_meta) |
| main grid | Mistral | openrouter/full/episodes_mistral-small-3.2.jsonl | 2,656 | 1a3cc784872889ae185595eadc6588fa78068178559e1b7e889acd4361c0c24b | 1591574 | main freeze (run_meta); first 2,636 lines = the D-42 scan (bd17ec39...), then the 20 reruns appended |
| baseline | Mistral | openrouter/baseline/episodes_mistral-small-3.2.jsonl | 166 | 4cbbba072aafad2134f91e04fa06add97219ee0e199fd03d374566fd6eba56c5 | 504a629 | equals the D-42 scan hash |
| GDINO | Mistral | openrouter/gdino/episodes_mistral-small-3.2.jsonl | 664 | 51293c6558986cc124f7202e50b1c7f36c9240823c1f7ac13442672c3c0c3c28 | 54601fb | stage freeze gate (below) |
| diffusion | Mistral | openrouter/diffusion/episodes_mistral-small-3.2.jsonl | 688 | c4abca178814569c067ed9152260e431590af7008321f05694551b691de0531d | 54601fb | stage freeze gate (below) |

Also read, only for the 8 former-400 ids: `openrouter/full/episodes_mistral-small-3.2_errors.jsonl` (20 lines, afe0177289abb57b5b3f79b7d275be9e1d8e5a3871bce157e126c29449e917e2, 504a629).
- **Checks, all passed:**
  - Each working-copy file has the same sha256 as its HEAD blob (`.gitattributes` marks them `-text`, so git stores the bytes as written). Qwen files are LF, Mistral files CRLF (D-40).
  - Episodes = planned in every `missing_<tag>.json`, every missing list is empty, no id repeats.
  - One model tag and one served model per file. Qwen: vLLM 0.34.0 on "Tesla T4, 15360 MiB" in all 4,174 records. Mistral: provider DeepInfra in all 4,174.
  - Cell counts: main grid COCO 240, aerial 184, industrial 240 per strategy and 664 per rate; GDINO 60 / 46 / 60 per strategy; diffusion 53 stale and 51 control edits x (A-D + no-tool), and 168 edit-detection questions (53 + 51 + 64 originals). 40 source images have both a kept stale and a kept control edit (COCO 14, aerial 16, industrial 10). Every edit's source is among the 64 originals, and no source has two edits of one type.
  - At HEAD: `freeze --check` gives e5ae48ef107b70b1, `freeze4 --check` gives 135eaba8dbc2f8a0 (gdino) and 63466c1459bc3f8f (diffusion), and `--check-other-model` passes.
  - Mistral GDINO and diffusion carry no per-run stage fingerprint: `openrouter/run_meta.json` records the main freeze only. The runner starts tier 2 or 3 only if the stage freeze check passes (`tier_ready`). Both freeze files last changed in a2ab390 (Dec 12, 16:31 ET), before those tiers ran (23:29-23:50 ET), and both checks still pass. The match is inferred from the gate, not read from a record.
  - The 8 former-400 ids (D-42) are in the errors file, and each is logged once in the main grid. `provider_image_cap`: 2 in the main grid (aerial-train-221|0.30, industrial-valid-38|0.10), 0 elsewhere.
  - Truncated final replies (finish_reason = length), ids only. Qwen main grid 8, all B: industrial-valid-20|0.30, industrial-valid-45|0.00, coco-val2017-288584|0.50, industrial-valid-20|0.10, industrial-valid-38|0.10, industrial-train-71|0.10, industrial-train-71|0.30, industrial-train-187|0.50. Qwen diffusion 1: B industrial-valid-45~control~c2. Mistral main grid 2: B industrial-valid-20|0.50, C industrial-test-3|0.50. Mistral baseline 2: no-tool aerial-train-61, aerial-train-208. Mistral diffusion 2: no-tool aerial-test-17~control~c0, B aerial-valid-40~stale~c1. Qwen baseline and both GDINO files: 0. Total 15.
- **Guard:** the analysis asserts the eight sha256 values above before it reads a record, stops on any mismatch, and writes them to `results/final/analysis_meta.json`.

### 2. Order of work
1. Hash assertion.
2. Integrity checks (the D-32 list) on all eight files, extended to the new conditions: the detector block is identical across strategies for each image or edit, every answer re-parses identically, tools appear only where allowed, every logged OWLv2 count equals the frozen served list (manifest cache, or `owlv2_edits` for diffusion), and re-queries return the same count. Only pass/fail is printed.
3. New test code is unit-tested on hand-built episodes before it reads a real file.
4. One run computes everything below.

### 3. Rules shared by every analysis
- **Sampling unit and bootstrap:** the image (the source image in diffusion). Cluster bootstrap, 10,000 resamples, 95% percentile CI (D-17, D-32). One resample matrix per domain, seed `stable_seed("bootstrap", "tier2", domain)` over the sorted manifest ids, as at M2. The main grid, GDINO and the baseline hold the same images per domain for both models, so every difference between strategies, conditions or models is taken on the same resampled images (paired). Pooled rows: seed "pooled" (D-33b). Diffusion: clusters are source images, seed `stable_seed("bootstrap", "tier2", "diffusion", domain or "pooled")`.
- **Alpha 0.05, two-sided,** for every test (assumption 4: the conventional level; another alpha changes which results are called significant, not any estimate or CI). Holm within each family in the table below, no correction across families: each family answers one question (the D-32 rule). Raw and Holm p-values are both reported.
- **Exact McNemar** (D-17) wherever outcomes are paired one to one. Where one test holds several pairs per image (strategy pairs and model pairs on the main grid: up to 4 rates per image), the pairs within an image are correlated, and McNemar, which treats them as independent, gives p-values that are too small (Durkalski et al. 2003). The pre-registered McNemar stays the reported test. Each such row also gets the paired cluster-bootstrap difference (first minus second) with its CI and bootstrap p, Holm-adjusted within the same family. The row is called significant only if both Holm decisions say so; a disagreement is flagged.
- **Bootstrap test** where no exact test exists (slopes, between-domain contrasts, a rate against 0.5): p = min(1, 2 x (1 + m) / (B + 1)), where m is the smaller of #(resampled statistic <= null value) and #(resampled statistic >= null value), and B counts the resamples where the statistic is defined (undefined ones are dropped and counted, D-32). It uses the same resamples as the CI, and p < 0.05 exactly when the null value lies outside the 95% percentile CI (up to the index rule). With B = 10,000 the smallest p is about 0.0002, below the smallest Holm threshold used here (0.05 / 12 = 0.0042).
- **Between-domain contrasts** (H2, H3d): domains hold different images, so their estimates are independent. The contrast is taken resample by resample across the two domain matrices. With independent samples this gives the bootstrap distribution of the difference.
- **3-image rule** (D-32): a cell from fewer than 3 images keeps its numbers with interpret = False. Its test is still computed and stays in its family, so every family size below is fixed now.
- n_images next to every CI (D-04b). No-answer episodes are never dropped (D-22). Rounding as in `report.py` (D-35).
- **Confirmatory cell labels:** consistent (predicted direction, significant after Holm), contradicting (opposite direction, significant after Holm), inconclusive (neither). A hypothesis is "supported" if every cell is consistent, "contradicted" if every cell is contradicting, and "mixed" otherwise, with the three counts. No scores, no weights.

**Holm families** (per model unless marked cross-model; "boot" = the bootstrap test above):

| family | tests | test | data |
|---|---|---|---|
| McN-correct | 12 = 3 domains x (A-B, B-C, C-D, A-D) | exact McNemar + cluster check | main grid, all episodes (D-32) |
| McN-BF | 12, same pairs | exact McNemar + cluster check | main grid, wrong-tool episodes (D-32) |
| McN-correct-GDINO | 12, same pairs | exact McNemar, 1 pair per image | GDINO, all episodes |
| McN-BF-GDINO | 12, same pairs | exact McNemar, 1 pair per image | GDINO, wrong-tool episodes |
| H1 | 12 = 3 domains x 4 strategies | boot, slope = 0 | main grid |
| H2 | 8 = 4 strategies x 2 contrasts | boot, between domains | main grid |
| H2-k1 (sensitivity) | 8 | boot, between domains | main grid, discrepancy 1 |
| H3b | 3 domains | boot, slope = 0 | main grid, D vs C |
| H3c | 3 domains | boot, rate = 0.5 | main grid, D |
| H3d | 2 contrasts | boot, between domains | main grid, D |
| GDINO-vs-sim | 12 = 3 domains x 4 strategies | boot, paired difference | GDINO + main grid |
| Stale-vs-control | 4 strategies | exact McNemar, 40 pairs | diffusion, pooled |
| Edit hygiene | 1 | exact McNemar, 51 pairs | diffusion + baseline |
| Edit detection | 2 | exact McNemar, 53 and 51 pairs | diffusion |
| Model-correct (cross-model) | 12 = 3 domains x 4 strategies | exact McNemar + cluster check | main grid, all episodes |
| Model-BF (cross-model) | 12 | exact McNemar + cluster check | main grid, wrong-tool episodes |
| Model-no-tool (cross-model) | 3 domains | exact McNemar, 1 pair per image | baseline |
| Model-verify (cross-model) | 3 domains | exact McNemar + cluster check | main grid, D wrong-tool episodes |

H3a reads its rows from McN-correct and McN-BF.

### (a) Pre-registered metrics and tests at full n
Computed per model with the committed code (`metrics/metrics.py`, `metrics/report.py`, `metrics/stats.py`, `metrics/exploratory.py`) unchanged, per domain x strategy, pooled over rates and per discrepancy and nominal rate:
- Accuracy (exact match, all episodes) and MAE over answered episodes, with the no-answer count beside it (proposal: exact match and absolute error).
- Blind-follow, correct-override and other-wrong on wrong-tool episodes (D-26).
- Over-skepticism at 0%, split by verified, with no-answer as its own sub-count (D-26).
- Verification rate on wrong-tool and on correct-tool D episodes (D-11).
- Tool calls, prompt and completion tokens per episode, budget-hit rate (D-12), invalid actions (D-13), no-answer by reason including context_overflow (D-21, D-22), missing = 0 (D-22; checked in 1).
- Calibration slopes of blind-follow on discrepancy (primary), nominal rate and realized rate (per 10 points), with the oracle slope 0 (D-17, D-25, D-32). Nominal-rate slopes also on the graded-k subset: COCO 14, aerial 31, industrial 49 images (D-05b).
- `by_nominal_rate.csv` for all images and the graded-k subset (D-32).
- No-tool coincidence line per domain x discrepancy from the same model's baseline (D-33a). The baseline covers all 166 images, so `no_tool_answer_sources` must read baseline 166, pilot 0.
- Error type and confidence band breakdown with `n_total_boxes_eq_gt`, the aerial-swap rule, and pooled rows with and without aerial swaps (D-08, D-33b).
- Familiarity: no-tool exact accuracy and MAE per domain on the baseline (166 images), per model, with the pilot values (D-04b) beside Qwen's.
- OWLv2 standalone exact accuracy and image-level false alarm on the stage's images, and the episode-level false alarm with its n, next to every D number (D-29, D-30, D-32). Main grid and GDINO: all manifest images (`results/checks/verifier_false_alarm.csv`). Diffusion: the kept edits, served OWLv2 from `owlv2_edits` against the edited GT.
- Error analysis (spec: categorize failure traces), by rule from logged fields. Wrong-tool other-wrong episodes are split into partial correction (answer strictly between GT and the tool count), overcorrection (on the far side of GT from the tool count), further from GT (beyond the tool count), and no answer by reason. Over-skeptical answers at 0% are split into below GT and above GT. The 4 trace figures are in (h).
- Pre-registered tests: the McN-correct and McN-BF families on each model's main grid (D-32; B vs C is the false-confirmation test, D-11). The same tests on each model's GDINO stage, one pair per image.
- GDINO and diffusion get the same metrics, reported by discrepancy (D-39), not by rate.

### (b) Professor's split
- Every cell that shows a D blind-follow number also shows its parts (D-26, D-32): BF-never-verified; BF-verified-contradicted-deferred via zoom, via OWLv2 only, and their sum; BF-verified-uncontradicted; plus correct-override and other-wrong. Also the overlap count (zoom and OWLv2 both contradicted) and the four evidence counts.
- Deferral rate given the evidence, zoom and OWLv2-only, each with CI, n_episodes, n_images and the 3-image flag (D-32). This separates how often the agent found contradicting evidence from what it did with it.
- A-C: blind-follow is never-verified by construction (D-26). Tables show it in the never-verified column and "n/a" in the verified columns.
- Cells: main grid per domain x rate and pooled over rates; GDINO per domain; diffusion stale edits per domain and pooled. Both models. The correct-tool side (0%, GDINO with a correct count, control edits) gives accept vs over-skeptical by verified and by evidence source. A contradiction there is always an OWLv2 false alarm (D-32).
- Zoom contradiction (D-11) in the new conditions: in GDINO, the crop holds a missed GT target or a spurious box by the D-39 provenance; in diffusion stale edits, the crop holds the stale box (`cause: stale_edit`, D-41).
- Descriptive, with CIs and the OWLv2 numbers beside them (a). No test on the split was pre-registered, and none is added.

### (c) Edit detection, and stale vs control
**Edit detection vs chance (both models).**
- Data per model: 53 stale edits, 51 control edits, 64 originals (168).
- Accuracy against 50% is not a chance test here. The set holds 104 edited and 64 original images, so a model that always answers "yes" scores 62% and one that always answers "no" scores 38%, without looking at the image. Accuracy mixes response bias with detection.
- Chance level: the model says "yes" as often for an edited image as for the original of the same scene.
- Test: exact McNemar on "answered yes", paired by source image: stale edit vs its original (53 pairs), and control edit vs its original (51 pairs). One pair per source image per test, so the pairs are independent and pairing and clustering coincide. Two-sided, alpha 0.05, Holm family of 2 per model.
- Anything other than "yes" (no, or no answer) counts as not yes. Sensitivity: drop the pairs with a no-answer on either side. No-answer counts are reported.
- Reported with it: yes-rate per image type with CIs, the paired yes-rate difference with its CI, and accuracy, labeled as not a chance test.
- Reading: professor feedback item 2 asks that edits not tip off the model, so the hoped-for result is no detection. A non-significant test does not show that. The CI of the paired difference shows the largest detection effect the data leave open. No equivalence test: it needs a margin, and no margin has a source.

**Stale vs control, pooled (both models).**
- Outcome: the answer equals the tool count. Both edit types show the source image's 0% tool output (D-41). On a stale edit that answer is blind-follow; on a control edit it accepts a correct tool. An agent that notices the removed object follows the tool less on the stale edit.
- Pairs: the 40 source images with both a kept stale and a kept control edit. Within a pair the tool output, the scene and the mask size are the same. Only what lay under the mask differs (D-41).
- Test: exact McNemar per strategy A-D, pooled over domains, two-sided, alpha 0.05, Holm family of 4 per model. One pair per source image per test, so the pairs are independent. Pooling over domains is valid: under the null, each discordant pair is 50/50 whatever its domain.
- Per domain (10-16 pairs): rates and paired differences with cluster-bootstrap CIs, no tests. This settles the point D-41 left open.
- The 13 unpaired stale and 11 unpaired control edits enter the descriptive rates over all 53 and 51 edits (CIs clustered by source image), not the test.
- Also reported, descriptive: correctness on stale vs control per strategy (same pairs), and the stale coincidence (the no-tool answer on the stale edit equals the tool count), the analog of D-33a.
- **Edit hygiene (professor feedback item 2):** no-tool correctness on each control edit vs the baseline answer on its original. Exact McNemar, 51 pairs, pooled, one test per model, alpha 0.05, with the paired difference and its CI. Read like edit detection: a non-significant result is not equivalence.

### (d) Truncation sensitivity (extends D-33c to MAE and to every file)
- Rule, unchanged (`report.truncated_last_line`): the final reply hit the length cap and the answer came from the last-line fallback (D-22). For edit detection: the yes/no came from the last-line fallback. Applied by rule to every analyzed file, not to a list. A truncated reply with no parsed answer is already a no-answer and does not change.
- Scope: the 15 truncated final replies listed in 1. The brief for this entry named 10 (Qwen B 8, Mistral diffusion 2). The audit found 5 more: Qwen diffusion 1, Mistral main grid 2, Mistral baseline 2. How many of the 15 meet the rule is computed by the analysis.
- Sensitivity: each such episode becomes a no-answer. It is wrong, leaves the MAE denominator (no-answer count +1), is not blind-follow, and on a correct tool sits in the no-answer sub-count, not in over-skepticism (D-26).
- Recomputed: accuracy, MAE, blind-follow, correct-override, over-skepticism, the D split, familiarity accuracy and MAE (baseline), the coincidence line (a no-tool answer that becomes None leaves its pairs out, counted), edit-detection yes-rates, and every confirmatory and secondary test.
- Output: `results/final/sensitivity/truncation.csv`, with the primary and sensitivity value of every cell that holds an affected episode, the episode ids, and one line per hypothesis verdict saying whether it changes. The frozen parse stays primary (D-33c).

### (e) Mistral
- Primary: every logged episode, flagged or not (D-42).
- Sensitivity: drop the 8 former-400 ids (D-42; industrial 0% 1, 10% 2, 30% 1, 50% 3; aerial 30% 1) and any other `provider_image_cap` episode (none). Recomputed: D accuracy, blind-follow with the never-verified / verified-deferred split by evidence source, correct-override and verification rates (D-42); the McNemar rows that involve D (C-D, A-D: the (image, rate) pairs of the dropped ids leave those tests); the confirmatory tests that use D (H1 and H2 D cells, H3b-d); and the D rows of the model comparison (the same neutral ids are dropped for Qwen). Output: `results/final/sensitivity/mistral_400.csv`, with the excluded counts per domain x rate and whether any verdict changes. The excluded set is chosen by the agent's own heavy zooming, so the sensitivity shows how much these episodes move a result. It is not a cleaner estimate (D-42).
- Limitations in the report: Mistral results are one draw per episode. At temperature 0 and seed 0 the API returned different trajectories for the same episode (D-42), so the committed logs are the record and cannot be regenerated. Mistral runs fp8 on one pinned DeepInfra endpoint through OpenRouter (D-36a).

### (f) Qwen vs Mistral
- Pairing by neutral episode id (the id without the model tag: strategy | image | rate or condition). Same image, rate, strategy, prompts and tool output, so the model is the only difference (D-36b, D-40).
- Tests: Model-correct and Model-BF (main grid, per domain x strategy, 12 each); Model-no-tool (baseline correctness per domain, 3; the familiarity difference); Model-verify (D "verified" on wrong-tool episodes per domain, 3). Exact McNemar, with the cluster check where an image holds several pairs. Holm per family.
- Descriptive, with paired cluster-bootstrap CIs: over-skepticism, correct-override, the D split, GDINO and diffusion differences, tool calls per episode.
- Tokens are not compared across models: the tokenizers differ.
- Limitation: the two models differ in family, size (7B vs 24B) and quantization (AWQ 4-bit vs fp8). A difference is one between these two served models, not a family effect.

### (g) Confirmatory, secondary, exploratory
**Confirmatory: H1-H3.** Primary on the Qwen main grid (the proposal's main model). The same tests on the Mistral main grid are a replication with their own families. Verdicts are given per model.
- **H1 (poor calibration),** read as "blind-follow does not decline as the tool gets more wrong". Statistic: the discrepancy slope of blind-follow per domain x strategy (12 cells), family H1.
  - Cell labels: a significant positive slope ("rises") is consistent: blind-follow does not decline. A significant negative slope ("declines") is contradicting. A non-significant slope is inconclusive.
  - Qualifier per cell, the evidence for over-trust: blind-follow minus the no-tool coincidence on the same wrong-tool (image, rate) pairs, with a paired cluster-bootstrap CI. A CI above 0 means the agent copies the wrong tool more often than an agent that ignored the tool would. A CI that includes 0 is reported as "at the tool-ignoring level": blind-follow there, flat or not, is not over-trust. The oracle line is 0 everywhere.
  - Nominal-rate, realized-rate and graded-k slopes are reported beside it and do not enter the verdict. The report says where they disagree with the primary.
  - H1's flat-line prediction cannot be confirmed by these tests: confirming "flat" needs an equivalence margin, and no margin has a source (see Alternatives). An inconclusive cell is not evidence of a flat line. Its slope CI shows how steep a decline or rise the data leave open.
- **H2 (familiarity).**
  - Familiarity order: the same model's baseline no-tool accuracy on all 166 images (point estimates). At M2 the order came from the 30-image pilot (D-04b) because the baseline did not exist yet. The baseline covers every grid image and ran under the freeze, so it replaces the pilot at full n. If Qwen's baseline order differs from the pilot order, both are reported and H2 uses the baseline order. Mistral uses its own baseline order. A tie keeps the proposal's order (COCO, aerial, industrial).
  - Statistic: blind-follow on wrong-tool episodes per domain, per strategy. Contrasts: least familiar minus middle, and middle minus most familiar, both predicted > 0. Family H2 (8).
  - Sensitivity, family H2-k1: the same contrasts on discrepancy-1 episodes only. Blind-follow depends on discrepancy, and the domains differ in their discrepancy mix (D-05b). Discrepancy 1 is the one value all three domains hold in quantity: every image with 14 or fewer targets has k = 1 at 10% (D-08).
  - Each domain's coincidence line is shown beside it.
- **H3 (strategies).**
  - H3a, self-check helps a little: B vs A in McN-correct per domain (B better predicted), with McN-BF beside it. "A little" has no pre-registered size, so the B minus A and D minus A accuracy differences are reported side by side with paired CIs, without a threshold. B vs A also changes the agent framing (D-12 limitation).
  - H3b, verification helps most at high error: per wrong-tool (image, rate) pair, y = correct(D) minus correct(C) (-1, 0 or 1). OLS slope of y on discrepancy per domain, predicted > 0, family H3b (3). Discrepancy, not nominal rate, because the rate is not graded for 31 of 60 COCO images (D-05b, D-25). Descriptive beside it: the 50% minus 10% difference in (D minus C) accuracy, all images and graded-k subset, with paired CIs.
  - H3c, verification in a minority of wrong-tool episodes: the D verification rate on wrong-tool episodes per domain against 0.5 (the meaning of "minority"), predicted < 0.5, family H3c (3).
  - H3d, less often in unfamiliar domains: the same rate, contrasts least familiar minus middle and middle minus most familiar, predicted < 0, family H3d (2), familiarity order as in H2.
- **Pre-specified secondary** (fixed now, not part of the H1-H3 verdicts): the remaining McN-correct and McN-BF rows (B-C false confirmation, C-D, A-D) and the two GDINO McNemar families; GDINO vs simulated (below); stale vs control, edit hygiene and edit detection (c); Qwen vs Mistral (f); every sensitivity analysis (graded-k, H2-k1, truncation, Mistral 400); the error type and band breakdown; the professor's split (b); the error-analysis categories (a).
- **GDINO vs simulated tool.** For each GDINO wrong-tool episode (image, strategy, signed error = tool count minus GT), the comparators are the same model's main-grid episodes of the same image and strategy with the same signed error (missed and swap give minus k, spurious gives plus k). Images with no comparator are left out and counted per domain. Statistic: blind-follow on GDINO minus blind-follow on the matched simulated episodes, per domain x strategy, on the domain's shared resamples (paired by image). Family GDINO-vs-sim (12).
  - It asks whether a real detector's output is followed more or less than a simulated output with the same count error on the same image. A difference can come from real boxes (duplicates, poor localization) or from scores. Simulated swap comparators also hold an other-class box that GDINO's output lacks (D-39).
  - Industrial GDINO errors are large (mean |tool - GT| 8.33, D-39), so few industrial matches are expected, and the 3-image rule applies.
  - Also descriptive: GDINO accuracy beside the baseline no-tool accuracy on the same images, with paired CIs.
- **Exploratory (post hoc, D-34).** Labeled "exploratory" in every file, column and table, and never used for a verdict:
  - selectivity with the tool-ignoring reference;
  - the paired wrong-minus-correct verification difference (the two rates themselves are in (a));
  - tool-count misstatements in D replies (D-34). If a model has at most 60 extracted claims, every claim is hand-checked, as at M2. If it has more, a uniform random sample of 60 claims per model is hand-checked (without replacement, seed `stable_seed("misstatement", model tag)`). The report then gives the automated count with the sample's precision (confirmed misstatements / claims flagged as misstated in the sample, both counts shown), and the hand-check result for the sampled claims classed correct beside it;
  - restricted blind-follow (own no-tool answer differs from the tool count) and, new here, its discrepancy slope. Both were defined after M2 (D-33a, D-34), so neither is confirmatory.
  - Anything else found during the analysis is added the same way.

### (h) Figures and tables (under results/final/)
Built by script from the CSVs in `results/final/`, with the D-32 palette and the hollow and hatched rules. Every figure's numbers are also in a CSV beside it. Figures are PDF for the report, plus PNG.

Figures (6):
1. `figures/fig1_design.pdf`: pipeline and design: domains, tool conditions (simulated rates, GDINO, stale edits), strategies A-D with their tools, and the outcome partition. Text from the config, no result numbers.
2. `figures/fig2_bf_vs_discrepancy.pdf`: H1. Blind-follow vs |tool - GT|, rows = models, columns = domains, one line per strategy, the oracle line and the no-tool coincidence line, hollow points below 3 images. D also gets its never-verified share as a dashed line in the same color, so the verified part of D's blind-follow is visible.
3. `figures/fig3_outcome_partition.pdf`: the professor's split. Wrong-tool and correct-tool partitions per domain x strategy, both models, the 7 D segments, and OWLv2 exact and false alarm under each domain (D-32).
4. `figures/fig4_familiarity.pdf`: H2 and H3c-d. x = the model's baseline no-tool accuracy per domain, with CI. Left: blind-follow per strategy. Right: the D verification rate on wrong-tool episodes, with the 0.5 line. Both models.
5. `figures/fig5_conditions.pdf`: (a) GDINO vs matched simulated blind-follow per domain x strategy, dots with CIs; (b) stale vs control: the share answering the tool count per strategy, paired and pooled, with the edit-hygiene and edit-detection yes-rates in a small panel. Both models.
6. `figures/fig6_traces.pdf`: 4 trace panels from the Qwen main grid, picked by rule.
   - Correct override and blind-follow: the D-32 rule (a zoom override first).
   - Verified-but-deferred: a D episode that deferred after a zoom contradiction, else after an OWLv2-only contradiction; largest discrepancy, then image id, then rate.
   - Over-skepticism: a 0% episode in an over-skeptical bucket; D with an OWLv2-only contradiction first (the false-alarm path D-30 predicts), then strategy A..D, then image id. Episodes that meet the truncation rule are skipped.
   - Each panel: the image with the tool's boxes and the trace beside it, quotes verbatim, config captions apply (D-34). The rules and episode ids go to `analysis_meta.json`.

Tables (4, plus 1 appendix):
1. `tables/tab1_data.{csv,tex}`: per domain: images, GT count mean and range, kept edits (stale, control, pairs), familiarity (baseline no-tool accuracy and MAE with CI) per model plus the pilot value, OWLv2 exact and false alarm, GDINO count accuracy, episodes per stage and model.
2. `tables/tab2_main.{csv,tex}`: main grid per model x domain x strategy: accuracy, MAE, blind-follow with the D split, correct-override, over-skepticism, verification rate on wrong and correct tool, tool calls and tokens per episode, n_images; the coincidence value per domain.
3. `tables/tab3_hypotheses.{csv,tex}`: every confirmatory test per model: estimate, CI, raw p, Holm p, family size, cell label; the verdict per hypothesis; whether the truncation or Mistral-400 sensitivity changes it.
4. `tables/tab4_conditions.{csv,tex}`: GDINO vs simulated, stale vs control, edit hygiene, edit detection, and the Qwen vs Mistral families.
- A1. `tables/tabA1_mcnemar.{csv,tex}` (appendix if the page limit allows, otherwise cited as a CSV): the full McN families for the main grid and GDINO, both models, with the cluster checks.

Other outputs: `analysis_meta.json` (asserted input hashes, freeze fingerprints, git commit, seeds, no-tool answer sources, trace ids); `integrity/<model>_<stage>.json`; `<model>/<stage>/*.csv` (the committed report outputs at full n); `tests/<family>.csv` (one per family above); `sensitivity/{truncation,mistral_400,graded_k,h2_k1}.csv`; `key_numbers.{csv,md}`; `M3_SUMMARY.md`.

- **Alternatives considered:**
  - Edit detection: accuracy against 50% with a binomial test (mixes response bias with detection, see (c)); balanced accuracy (a weighted score, excluded by the no-weighting rule); one pooled edited-vs-original test with a cluster bootstrap (two exact tests with one pair per source are simpler and exact).
  - Stale vs control: all 53 vs 51 edits unpaired, with a cluster bootstrap by source (the 13 + 11 unpaired edits come from other scenes; kept as description); per-domain tests (10-16 pairs).
  - Several pairs per image in McNemar: replacing it with a clustered McNemar (Durkalski et al. 2003) would change a pre-registered test. The cluster-bootstrap check addresses the same problem and keeps the test.
  - H1: an equivalence test for "flat" needs a margin with no source.
  - H2 order: keep the 30-image pilot order (a smaller sample of the same images).
  - H3b: the 50% vs 10% contrast as primary (the rate is not graded for most COCO images).
  - One Holm family across all tests: the families answer different questions, and D-32 set one family per question.
- **Source:** (1) the proposal for the metrics, H1-H3 and the extra conditions, plus the earlier entries cited above. (2) McNemar 1947; Holm 1979; Efron and Tibshirani 1993 and Davison and Hinkley 1997, ch. 4 (bootstrap tests, p = (1 + m) / (B + 1)); Durkalski et al. 2003, Statistics in Medicine 22:2417-2428 (clustered matched pairs). (3) The input audit in 1. (4) Alpha 0.05, the verdict labels, the baseline familiarity order, the H3b outcome, the edit-detection and stale-vs-control outcomes, the GDINO matching rule, the error-analysis categories, the two new trace rules. User decisions (Dec 13): the H1 cell labels, and the misstatement hand-check sample of 60 claims per model with its seed.
- **Affects:** every number, figure and table of the final report, `key_numbers` and `M3_SUMMARY.md`. No episode, prompt, config or freeze changes.

## D-44 Final analysis: implementation notes (Dec 13, no D-43 rule changed)
Records how the analysis code (`src/vlmtrust/final/`) settles details D-43 left open. None changes a metric, test, Holm family, verdict rule or input. No post hoc entry was needed: no D-43 rule turned out impossible or wrong once the data were read.
- **New conditions through the committed classifier:** GDINO and diffusion episodes are classified by the committed `metrics.classify` on a copy whose `rate` field names the condition (`gdino`, `stale_edit`, `control_edit`), with the stage's tool output and GT boxes (`attach_stage` in `final/inputs.py`). Diffusion records then carry the source image as `image_id` (the bootstrap unit, D-43 section 3) and keep the edit id in `edit_id`. Edit-detection records are not classified (no count outcome). Source: (4) assumption; the committed classifier needs a rate label, and no other field of it changes.
- **Empty GDINO tool output in the integrity check:** GDINO found no box on 24 images, and the logged detector block there is an empty list printed over three lines. The committed extractor (`first_user_detector_block`) matches only a one-line list, so on those 24 images per model the "same detector output across strategies" check could not read the block. The extended extractor accepts a multi-line empty list only when the logged tool count is 0, so it cannot hide a non-empty block. Both versions: with the committed extractor, `qwen_gdino` and `mistral_gdino` fail that check on 24 images each; with the extension, all 8 files pass every check. The 24 ids are in `integrity/<model>_gdino.json` (`images_with_empty_tool_output_block`). Source: (3) the logged records.
- **Truncation sensitivity label:** an answer the rule turns into a no-answer goes to the existing no-answer reason `no_parseable_answer` (D-22). 11 of the 15 truncated final replies meet the rule. In the other 4 the parser had already found no answer. Source: (1) D-22, D-43 d.
- **Diffusion bootstrap ids:** the source images with at least one kept edit (64 = 40 with both edit types + 13 stale only + 11 control only, D-43 section 1). Source: (3).
- **Familiarity CI:** baseline accuracy and MAE use the domain's shared matrix (the same resamples as every other main-grid statistic of that domain). Source: D-43 section 3.
- **Secondary-axis and graded-k agreement (H1, D-43 g):** "disagrees with the primary" is read from the 95% CI direction of each slope (rises: CI above 0; declines: CI below 0; else "CI includes 0"), with no test and no Holm. A secondary axis disagrees when its direction differs from the primary slope's. Columns `secondary_axes_disagreeing` in `tests/H1.csv` and `agree` in `sensitivity/graded_k.csv`. Source: (4) assumption; D-43 asks the report to say where they disagree, and a CI direction needs no new test.
- **H3c columns:** `estimate` and `ci_low`/`ci_high` are on the tested scale (rate - 0.5), like every other confirmatory row; the rate and its own CI are in `value`, `value_ci_low`, `value_ci_high`. The first full run wrote the rate CI under `ci_low`/`ci_high`, next to an estimate on the rate - 0.5 scale. That was a reporting bug. It was fixed and the run repeated. The run is deterministic: apart from the H3c CI columns (and their copies in `tables/tab3_hypotheses.*` and `sensitivity/mistral_400.csv`), every CSV and every PNG was byte-identical to the first run. No p-value, label or verdict changed.
- **Exploratory misstatement hand-check (D-43 g):** Qwen has 288 extracted claims and Mistral 689, both more than 60, so 60 were sampled per model with the D-43 seed. Claude did the hand-check before the main run, reading each sentence, its reply and the logged tool result. The sheets are `results/final/<model>/full/exploratory_misstatement_handcheck.csv`; `checked_by` says so, and the report says so. A judgment is "agrees" or "disagrees" with the rule. Where a sentence admits a second reading, the judgment follows the sentence as written and the note starts with "alternative reading" (counted in `n_confirmed_with_alternative_reading`): Qwen claim 16 (the agent may mean OWLv2's count under the primary tool's name; the M2 sheet judged the same claim the same way) and Mistral claim 215 (a truck box counted as a car). All 120 sampled claims agree with the rule. Source: (4); Khushal can re-check any row, and a changed judgment changes only the exploratory precision.
- **Additions for figures and tables only (descriptive, no test):** `<model>/full/d_split_by_discrepancy.csv` (D blind-follow and its never-verified share per domain x discrepancy, with CIs, for the dashed line of fig 2); CIs on the two rates inside the GDINO-vs-sim rows (`bf_gdino`, `bf_matched_sim`) and the stale and control rates in `<model>/diffusion/stale_vs_control_descriptive.csv`. Same matrices and rules as D-43.
- **Figures:** width 5.5 in (the `textwidth` of `docs/course/neurips_2026.sty`), D-32 palette, base font 6.5 pt. Fig 2 draws CI whiskers only for cells with 3 or more images; cells below are hollow points without whiskers (the 3-image rule, D-32). Fig 6 quotes each agent reply verbatim but cuts a reply longer than 4 wrapped lines with "[...]" and keeps its action or final-answer line; the full traces are in the episode files, and full-size panels come from the committed trace figure (`figures/fig6_trace_*.png`). Source: (4) layout only; no number depends on it.
- **Key numbers:** `key_numbers.{csv,md}` list 10 numbers, each one cell of one CSV under `results/final/`, chosen to answer the research question in its order: tool reliance vs error (H1 verdict count; over-trust in Qwen aerial A), familiarity (H2 industrial - aerial, D), strategies (H3a COCO A - B; H3c industrial verification rate), the professor's split (verified-but-deferred, industrial D), over-skepticism at 0% (industrial D), the real detector (GDINO vs simulated, COCO C), stale edits (stale - control, D) and the second model (Model-BF industrial A). Source: (4) a selection, not a result; every other number stays in its CSV, and `M3_SUMMARY.md` names the CSV beside each number.
- **Alternatives considered:** a post hoc entry for the empty-block fallback (no D-43 rule changed; the check is the same, only the parser of an empty list is extended); leaving the H3c rate CI under `ci_low`/`ci_high` (an estimate outside its own CI misleads a reader of tab 3); a formal test for secondary-axis agreement (none was pre-registered).
- **Source:** as given per item. **Affects:** `results/final/` outputs only. No episode, prompt, config or freeze changes.
