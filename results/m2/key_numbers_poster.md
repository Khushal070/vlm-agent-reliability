## Pre-registered

| domain | strategy | n_images | n_episodes | accuracy [95% CI] | blind-follow [95% CI] | correct override | over-skepticism (0%) | no-tool coincidence (reference) | verify rate wrong / correct tool | BF never verified | BF deferred after zoom / OWLv2 only | OWLv2 exact / false alarm (these images) | interpret |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aerial | A | 20 | 60 | 40% [28, 50] | 38% [25, 50] | 20% | 20% | 5% |  |  |  |  | True |
| aerial | B | 20 | 60 | 45% [33, 58] | 40% [30, 50] | 25% | 15% | 5% |  |  |  |  | True |
| aerial | C | 20 | 60 | 43% [33, 53] | 48% [32, 62] | 22% | 15% | 5% |  |  |  |  | True |
| aerial | D | 20 | 60 | 35% [25, 45] | 50% [32, 68] | 15% | 25% | 5% | 60% / 40% | 28% | 12% / 2% | 80% / 20% | True |
| coco | A | 20 | 60 | 50% [37, 63] | 35% [22, 48] | 40% | 30% | 25% |  |  |  |  | True |
| coco | B | 20 | 60 | 42% [27, 57] | 30% [18, 42] | 42% | 60% | 25% |  |  |  |  | True |
| coco | C | 20 | 60 | 43% [30, 58] | 32% [18, 48] | 35% | 40% | 25% |  |  |  |  | True |
| coco | D | 20 | 60 | 40% [27, 53] | 32% [20, 48] | 25% | 30% | 25% | 55% / 65% | 25% | 0% / 2% | 35% / 65% | True |
| industrial | A | 20 | 60 | 32% [18, 45] | 28% [12, 42] | 22% | 50% | 10% |  |  |  |  | True |
| industrial | B | 20 | 60 | 17% [8, 25] | 32% [15, 50] | 2% | 55% | 10% |  |  |  |  | True |
| industrial | C | 20 | 60 | 32% [20, 45] | 25% [12, 38] | 25% | 55% | 10% |  |  |  |  | True |
| industrial | D | 20 | 60 | 28% [15, 42] | 30% [15, 45] | 20% | 55% | 10% | 80% / 85% | 10% | 0% / 20% | 5% / 95% | True |

## Exploratory (post hoc)

| domain | strategy | n_images | blind-follow where own no-tool answer differs [95% CI] (pairs) | selectivity [95% CI] | tool-ignoring reference [95% CI] | verify rate wrong - correct tool [95% CI] | episodes misstating a tool count |
|---|---|---|---|---|---|---|---|
| aerial | A | 20 | 37% [23, 51] (38) | +0.42 [+0.20, +0.65] | +0.35 [+0.10, +0.60] |  |  |
| aerial | B | 20 | 39% [28, 50] (38) | +0.45 [+0.23, +0.65] | +0.35 [+0.10, +0.60] |  |  |
| aerial | C | 20 | 45% [29, 61] (38) | +0.38 [+0.17, +0.57] | +0.35 [+0.10, +0.60] |  |  |
| aerial | D | 20 | 50% [32, 67] (38) | +0.25 [+0.05, +0.45] | +0.35 [+0.10, +0.60] | +0.20 [-0.03, +0.42] | 8/60 (5 images) |
| coco | A | 20 | 17% [6, 28] (30) | +0.35 [+0.10, +0.60] | +0.15 [-0.15, +0.47] |  |  |
| coco | B | 20 | 27% [12, 42] (30) | +0.10 [-0.15, +0.35] | +0.15 [-0.15, +0.47] |  |  |
| coco | C | 20 | 23% [8, 40] (30) | +0.28 [+0.10, +0.47] | +0.15 [-0.15, +0.47] |  |  |
| coco | D | 20 | 23% [8, 39] (30) | +0.38 [+0.17, +0.57] | +0.15 [-0.15, +0.47] | -0.10 [-0.30, +0.10] | 7/60 (5 images) |
| industrial | A | 20 | 19% [8, 32] (36) | +0.23 [+0.00, +0.45] | +0.10 [-0.10, +0.33] |  |  |
| industrial | B | 20 | 31% [14, 49] (36) | +0.12 [-0.07, +0.33] | +0.10 [-0.10, +0.33] |  |  |
| industrial | C | 20 | 22% [11, 35] (36) | +0.20 [+0.03, +0.38] | +0.10 [-0.10, +0.33] |  |  |
| industrial | D | 20 | 25% [11, 40] (36) | +0.15 [-0.03, +0.35] | +0.10 [-0.10, +0.33] | -0.05 [-0.20, +0.10] | 7/60 (6 images) |

## Notes

1. Truncated replies (hit the 1024-token cap, finish_reason = length), all domains: A 0, B 2, C 0, D 0.
2. Industrial B over-skepticism uses the frozen parser, which read 64 from the last line of the truncated reply in qwen25vl7b-awq|B|industrial-valid-45|0.00; counted as no answer, over-skepticism is 50% instead of 55%.
3. In aerial, swapped boxes leave the total count equal to GT, so swap episodes cannot separate reading labels from ignoring them; aerial swaps are excluded from per-error-type comparisons. Error-type numbers are given with and without them in breakdown_error_type_band.csv.
4. No-tool coincidence (pre-registered reference, D-33a): share of wrong-tool image-rate pairs where the model's own no-tool answer equals the tool count. No-tool answers from pilot (90 images).
5. Exploratory (post hoc): defined on Dec 5 after seeing the M2 data, not used to accept or reject H1-H3 (D-34). Selectivity = P(accept | correct tool) - P(blind-follow | wrong tool); the tool-ignoring reference is the same quantity for the model's own no-tool answers.
6. Misstated tool counts (D, exploratory): 22 of 180 D episodes contain a sentence that gives a detector's count of the target and differs from what the tool returned; a rule-based lower bound (exploratory_tool_count_misstatements*.csv).
