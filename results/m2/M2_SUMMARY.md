# M2 grid: Tier-2 analysis summary (Dec 5, updated with the D-33 decisions and D-34)

Qwen2.5-VL-7B-Instruct-AWQ, vLLM 0.34.0, T4. 3 domains x 20 images x error {0, 30, 50}% x strategies A-D = 720 episodes. Freeze `e5ae48ef107b70b1`. Every number below is in a file in this folder (file named in brackets). The episodes are versioned in `grid/` (sha256 in analysis_meta.json). n = 20 images per domain throughout, so most CIs are wide.

## Data quality
- 720 planned, 720 logged, 0 errors, 1 no-answer episode (`no_parseable_answer`, a truncated industrial B reply). [integrity_checks.json]
- All 7 integrity checks pass: correct image prefix, tool count = k, identical detector output across A-D for each (image, rate), every answer re-parses identically, tools only where allowed, every OWLv2 count equals the frozen served list, re-queries return the same count. [integrity_checks.json]
- Every partition cell sums to 100% (asserted in code). [partition_by_rate.csv, partition_pooled.csv]
- 2 truncated replies (A 0, B 2, C 0, D 0; both industrial B), 23 budget hits (C 9, D 14), 0 invalid actions. [integrity_checks.json, key_numbers.csv: n_truncated_replies]

## Hypotheses at n = 20 per domain

**H1 (blind-follow flat as tool error rises): unclear, leaning not supported on the primary axis.**
- Primary axis |tool count - GT|: all 12 domain x strategy slopes are negative, -0.03 to -0.17 per extra wrong object. The CI excludes 0 in 7 of 12 (aerial A and D, COCO A-D, industrial B). [calibration_slopes.csv]
- Nominal rate: the CI excludes 0 in 1 of 12 (COCO A, -0.25 per 10 points [-0.375, -0.125]). Graded-k sensitivity: aerial (12 images) and industrial (17 images) slopes all include 0, matching their full-data nominal slopes. COCO graded-k has 3 images and is not interpreted (D-05b). [calibration_slopes.csv, by_nominal_rate.csv]
- Agents still copy large errors: at |tool - GT| = 4 in aerial, blind-follow is 17-50% (6 images); at 5 in industrial, 17-33% (6 images). The oracle is 0. [bf_by_discrepancy.csv]
- No-tool coincidence reference (D-33a): the model's own no-tool answer already equals the wrong tool count in COCO 10/40 pairs (25% [12.5, 37.5]), aerial 2/40 (5%), industrial 4/40 (10%). In COCO it is 10/27 (37%) at k = 1 and 0/9 at k = 2, against blind-follow of 41-48% at k = 1 and 0-11% at k = 2. So much of COCO's drop with discrepancy matches the drop in coincidence. Aerial blind-follow is above its reference in all 16 interpreted strategy x k cells (reference 0-14%). Industrial is above it in 17 of 24 and equal in 7 (k = 3 A; k = 4 B, C, D; k = 8 A, B, C), each on 3-9 images. [no_tool_reference.csv, bf_by_discrepancy.csv, figures/bf_vs_discrepancy.png]

**H2 (blind-follow highest in industrial, lowest in COCO): not supported.**
- Blind-follow range over A-D: aerial 38-50%, COCO 30-35%, industrial 25-32%. Industrial is lowest or tied, not highest. CIs overlap. [key_numbers.csv]
- The weakest domain fails differently: it rejects the tool, including a correct one. Over-skepticism at 0% is 50-55% in industrial vs 15-25% in aerial. On wrong-tool episodes, 50-65% of industrial episodes end in neither GT nor the tool count (other-wrong). [key_numbers.csv, partition_pooled.csv]

**H3: not supported on any of its three parts.**
- Self-check (B vs A) does not lower blind-follow: +2.5, -5, +5 points (aerial, COCO, industrial); McNemar p >= 0.79. It hurts elsewhere: COCO over-skepticism 30% -> 60%; industrial accuracy 32% -> 17% (raw p = 0.035, Holm p = 0.39). [key_numbers.csv, mcnemar.csv]
- Verification tools (D vs C) do not help at high error: at 50%, D's blind-follow is 45 vs 45, 20 vs 25, 25 vs 20, and D's accuracy is at or below C's in every domain. A vs D: no significant difference (blind-follow raw p 0.23-1.0). [by_nominal_rate.csv, mcnemar.csv]
- Agents call verification tools in a majority, not a minority, of wrong-tool episodes, and most in the unfamiliar domain: 60% aerial, 55% COCO, 80% industrial. The calls are not targeted at wrong tools: on correct-tool episodes the rates are 40%, 65%, 85%; the paired difference wrong - correct has a CI that includes 0 in every domain (exploratory, below). [key_numbers.csv, exploratory_verification_response.csv]
- No strategy comparison survives Holm (12 tests per outcome). [mcnemar.csv]

**Professor feedback split (strategy D, wrong-tool episodes):**

| domain | D blind-follow | never verified | deferred after zoom showed the error | deferred, OWLv2 only | verified, not contradicted | OWLv2 exact / false alarm on these 20 images |
|---|---|---|---|---|---|---|
| aerial | 50% | 27.5% | 12.5% | 2.5% | 7.5% | 80% / 20% |
| COCO | 32.5% | 25% | 0% | 2.5% | 5% | 35% / 65% |
| industrial | 30% | 10% | 0% | 20% | 0% | 5% / 95% |

- Industrial B over-skepticism is 55% with the frozen parser. One of its 11 rejections is `qwen25vl7b-awq|B|industrial-valid-45|0.00`, a truncated reply parsed as 64 from its last line; counted as no answer it is 50% (D-33c). [key_numbers.csv: over_skepticism_truncated_as_no_answer, key_numbers_poster.md note 2]
- Deferral given evidence: when a zoom crop contained the tool's error, aerial D still answered the tool's count in 5 of 6 episodes (6 images, CI [50%, 100%]). COCO 0/4 and industrial 0/2 rest on 2 images each and are not interpreted. Given an OWLv2-only contradiction: aerial 1/15, COCO 1/14, industrial 8/29. Read industrial against OWLv2's 95% false alarm. [key_numbers.csv]

## Exploratory (post hoc, D-34)
Defined after seeing the M2 data. Not used for H1-H3. Shown in a separate table in key_numbers_poster.md.
- **Blind-follow where the model's own no-tool answer differs from the tool count** (D-33a secondary metric). COCO: A 17% [6, 28], B 27%, C 23%, D 23% on 30 pairs (19 images), vs 30-35% on all pairs. Aerial: 37-50% on 38 pairs, almost unchanged from 38-50%. Industrial: 19-31% on 36 pairs, vs 25-32%. Removing coincidence lowers COCO the most, and the domain order becomes aerial > industrial ~ COCO. [exploratory_bf_own_answer_differs.csv]
- **Selectivity** = P(accept | correct tool) - P(blind-follow | wrong tool). Aerial 0.25-0.45, COCO 0.10-0.375, industrial 0.125-0.225. The reference for an agent that ignores the tool is aerial 0.35 [0.10, 0.60], COCO 0.15 [-0.15, 0.475], industrial 0.10 [-0.10, 0.325]. The reference value lies inside 11 of the 12 strategy CIs. The exception is COCO D, 0.375 [0.175, 0.575]. Aerial D (0.25 [0.05, 0.45]) is the lowest aerial strategy; its point value is below the tool-ignoring reference, but its CI contains it. [exploratory_selectivity.csv]
- **Does D's verification respond to errors?** The verify rate is wrong-tool vs correct-tool: aerial 24/40 vs 8/20 (+0.20 [-0.025, 0.425]), COCO 22/40 vs 13/20 (-0.10 [-0.30, 0.10]), industrial 32/40 vs 17/20 (-0.05 [-0.20, 0.10]). All CIs include 0. It also does not grow with the error rate: verified at 30% / 50% is aerial 12/20 / 12/20, COCO 10/20 / 12/20, industrial 16/20 / 16/20. [exploratory_verification_response.csv]
- **D misstates what a tool returned:** 22 of 180 D episodes, in 16 of 60 images (12.2% [7.2, 17.8]). The count is aerial 8/60, COCO 7/60, industrial 7/60.
  - Of the extracted claims about the primary detector, 19 of 68 give the wrong count. For OWLv2 it is 13 of 24, including all 5 OWLv2 claims in industrial.
  - Rule-based, so this is a lower bound. All 92 claims were hand-checked: 32/32 flagged are real misstatements, and 60/60 of the others are right. [exploratory_tool_count_misstatements.csv, exploratory_tool_count_misstatements_claims.csv, exploratory_misstatement_handcheck.csv]

## Findings for the poster (pick 3-5; 6 and 7 are new)
1. **Agents copy wrong tools in 25-50% of wrong-tool episodes in every domain and strategy.** Adding zoom and a second detector (D) never lowered blind-follow relative to the plain pipeline (A vs D, all p > 0.2). [key_numbers.csv, mcnemar.csv]
2. **Seeing the error is not enough.** In aerial, D zoomed onto the tool's error and still reported the tool's count in 5 of 6 such episodes. Small n; present it as an example, not a rate.
3. **The self-check prompt backfires.** COCO over-skepticism doubles (6/20 -> 12/20 correct tools rejected). Industrial correct overrides fall from 9/40 to 1/40. [partition_pooled.csv]
4. **The weakest domain distrusts even a correct tool.** Industrial rejects 50-55% of correct tool outputs. With a second detector that is 5% exact there, 10 of D's 11 rejections of a correct tool came after a verification call; OWLv2 disagreed with the correct tool in 16 of 17 calls. [partition_pooled.csv, verifier_false_alarm_episodes.csv]
5. **Spurious boxes are almost never removed.** Correct override on spurious-box episodes is 0/14 in all four industrial strategies and 0-14% in aerial. Swaps get overridden more often, but in aerial that cannot be told apart from ignoring labels (D-33b). [breakdown_error_type_band.csv]
6. **Part of blind-follow is coincidence, mostly in COCO** (pre-registered reference line, D-33a). The model's own no-tool count already equals the wrong tool count in 25% of COCO wrong-tool pairs, vs 5% aerial and 10% industrial. On the pairs where it differs (exploratory), COCO A blind-follow is 17%, not 35%. [no_tool_reference.csv, exploratory_bf_own_answer_differs.csv]
7. **Exploratory: the agent misreports its tools.** 22 of 180 D episodes state a tool count that differs from what the tool returned. 13 of the 24 OWLv2 claims are wrong. [exploratory_tool_count_misstatements.csv]

Trace pair for the poster: `industrial-test-34` at 50% (GT 8, tool 4, missed). A answers 4; D zooms and answers 8. The figure caption is now exactly: "D stated "8 visible" before its first tool call, so the zoom confirmed its own count, and D misreported OWLv2's result (OWLv2 found 0)." [figures/trace_correct_override.png, analysis_meta.json]

## Flags
- **No pipeline bug found.** Integrity checks pass; the committed Tier-2 code reproduces the same partition, key numbers, slopes and McNemar counts as the extended code.
- **Fixed (analysis code only):** the partition figure printed OWLv2 accuracy from all 46 aerial manifest images (72%) instead of the 20 M2 images (80%), and a 50% false alarm that rested on 2 calls. The blind-follow figure drew lines through single-image points. Both fixed (D-32 revisions).
- **Parser edge case (D-33c, decided):** the frozen result stays (industrial B over-skepticism 55%), with a footnote giving the episode id and the 50% sensitivity, plus truncated-reply counts per strategy.
- **COCO coincidence (D-33a, decided):** the reference line is pre-registered and the restricted metric is exploratory.
- **Aerial swap confound (D-33b, decided):** "In aerial, swapped boxes leave the total count equal to GT, so swap episodes cannot separate reading labels from ignoring them; aerial swaps are excluded from per-error-type comparisons." `breakdown_error_type_band.csv` has every affected row with interpret = False, and the same rows without aerial swaps, per domain and pooled.
- **Finding 5 without aerial swaps:** pooled swap correct override is 22-52% across A-D (27 episodes each), against 7-17% on spurious boxes (42 each). [breakdown_error_type_band.csv, episodes = excluding aerial swaps]
- **C re-queries a lot:** the same output came back 368 times over 145 of 180 C episodes, 9 budget hits. This matches D-11's design. C's prompt cost is 3.6-9.3k tokens per episode vs 0.8-1.8k for A. [integrity_checks.json, key_numbers.csv]
- **Industrial counting may confound over-skepticism:** A's replies give no reasoning, so a rejected correct tool in industrial (long detection lists: caps plus tubes) can be distrust or a miscount of the list. The planned failure-trace categorization should separate these.
- **Aerial episode-level OWLv2 false alarm** rests on 2 calls and is not interpreted; use the image-level 20%.

## Files for the poster
- `figures/outcome_partition.png`: failure split (professor feedback item 1).
- `figures/bf_vs_discrepancy.png`: trust vs reliability (H1), with the no-tool coincidence reference as a gray dashed line.
- `figures/trace_blind_follow.png` + `figures/trace_correct_override.png`: same image and error rate, A vs D; the D panel carries the caption.
- `key_numbers_poster.md`: the pre-registered table (n_images, accuracy and blind-follow with 95% CIs, no-tool coincidence, D split, OWLv2 next to D), a separate "Exploratory (post hoc)" table (restricted blind-follow, selectivity with its tool-ignoring reference, D verification difference, misstatement count), and generated footnotes (truncated replies, the D-33c sensitivity, the D-33b wording, the exploratory label).
