# Final analysis summary

Built by `python -m vlmtrust.final.summary` from the files under results/final/, following the analysis plan in D-43. Every number is copied as stored from the CSV named next to it (paths relative to results/final/). Rates are shares of episodes; CIs are 95% cluster-bootstrap percentile intervals over images (resamples per test: B_defined in each tests/<family>.csv); p-values are two-sided, Holm-adjusted within the family named in D-43 (family_size in each tests/<family>.csv).

## 1. Inputs and integrity

The analysis asserted the sha256 of the eight episode files and the errors file before reading a record, then ran the D-32 integrity checks extended to GDINO and diffusion (D-43 section 2).

| model | stage | integrity | source |
|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | full | PASS | `integrity/qwen_full.json` |
| Qwen2.5-VL-7B (AWQ) | baseline | PASS | `integrity/qwen_baseline.json` |
| Qwen2.5-VL-7B (AWQ) | gdino | PASS | `integrity/qwen_gdino.json` |
| Qwen2.5-VL-7B (AWQ) | diffusion | PASS | `integrity/qwen_diffusion.json` |
| Mistral Small 3.2 | full | PASS | `integrity/mistral_full.json` |
| Mistral Small 3.2 | baseline | PASS | `integrity/mistral_baseline.json` |
| Mistral Small 3.2 | gdino | PASS | `integrity/mistral_gdino.json` |
| Mistral Small 3.2 | diffusion | PASS | `integrity/mistral_diffusion.json` |

Episodes per domain (coco / aerial / industrial), from `tables/tab1_data.csv`:

| model | stage | episodes (coco / aerial / industrial) |
|---|---|---|
| Qwen2.5-VL-7B (AWQ) | full | 960 / 736 / 960 |
| Qwen2.5-VL-7B (AWQ) | baseline | 60 / 46 / 60 |
| Qwen2.5-VL-7B (AWQ) | gdino | 240 / 184 / 240 |
| Qwen2.5-VL-7B (AWQ) | diffusion | 231 / 250 / 207 |
| Mistral Small 3.2 | full | 960 / 736 / 960 |
| Mistral Small 3.2 | baseline | 60 / 46 / 60 |
| Mistral Small 3.2 | gdino | 240 / 184 / 240 |
| Mistral Small 3.2 | diffusion | 231 / 250 / 207 |

Familiarity: no-tool exact accuracy on the baseline images (n_images column), with 95% CI.

| model | domain | accuracy | 95% CI | MAE (answered) | n_images | familiarity rank | pilot accuracy | source |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | coco | 0.5167 | [0.3833, 0.65] | 0.6 | 60 | 1 | 0.4667 (n=30) | `qwen/baseline/familiarity.csv` |
| Qwen2.5-VL-7B (AWQ) | aerial | 0.3478 | [0.2174, 0.5] | 1.6087 | 46 | 2 | 0.3333 (n=30) | `qwen/baseline/familiarity.csv` |
| Qwen2.5-VL-7B (AWQ) | industrial | 0.2167 | [0.1167, 0.3167] | 2.15 | 60 | 3 | 0.1667 (n=30) | `qwen/baseline/familiarity.csv` |
| Mistral Small 3.2 | coco | 0.3333 | [0.2167, 0.45] | 1.1833 | 60 | 1 | n/a | `mistral/baseline/familiarity.csv` |
| Mistral Small 3.2 | aerial | 0.0652 | [0.0, 0.1304] | 5.3333 | 46 | 3 | n/a | `mistral/baseline/familiarity.csv` |
| Mistral Small 3.2 | industrial | 0.1667 | [0.0833, 0.2667] | 5.85 | 60 | 2 | n/a | `mistral/baseline/familiarity.csv` |

H2 and H3d take the order from each model's own baseline (D-43 g): Qwen coco > aerial > industrial, Mistral coco > industrial > aerial (familiarity_rank column above).

## 2. Confirmatory verdicts

From `tests/verdicts.csv`. Counts are consistent / contradicting / inconclusive cells. Supported = every cell consistent, contradicted = every cell contradicting, mixed otherwise (D-43 section 3). The sensitivity columns come from `sensitivity/truncation.csv` and `sensitivity/mistral_400.csv` (rows with section = verdict).

| model | hypothesis | verdict | cons. / contra. / incon. | cells | truncation changes verdict | Mistral-400 changes verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | H1 | contradicted | 0 / 12 / 0 | 12 | no | n/a (Qwen episodes leave only the model comparison) |
| Qwen2.5-VL-7B (AWQ) | H2 | mixed | 4 / 4 / 0 | 8 | no | n/a (Qwen episodes leave only the model comparison) |
| Qwen2.5-VL-7B (AWQ) | H3a | mixed | 0 / 1 / 2 | 3 | no | n/a (Qwen episodes leave only the model comparison) |
| Qwen2.5-VL-7B (AWQ) | H3b | mixed | 0 / 0 / 3 | 3 | no | n/a (Qwen episodes leave only the model comparison) |
| Qwen2.5-VL-7B (AWQ) | H3c | mixed | 0 / 1 / 2 | 3 | no | n/a (Qwen episodes leave only the model comparison) |
| Qwen2.5-VL-7B (AWQ) | H3d | mixed | 0 / 1 / 1 | 2 | no | n/a (Qwen episodes leave only the model comparison) |
| Mistral Small 3.2 | H1 | mixed | 0 / 4 / 8 | 12 | no | no (counts 0 consistent / 4 contradicting / 8 inconclusive -> 0 consistent / 3 contradicting / 9 inconclusive) |
| Mistral Small 3.2 | H2 | mixed | 2 / 0 / 6 | 8 | no | no |
| Mistral Small 3.2 | H3a | mixed | 0 / 0 / 3 | 3 | no | no |
| Mistral Small 3.2 | H3b | mixed | 0 / 0 / 3 | 3 | no | no |
| Mistral Small 3.2 | H3c | mixed | 1 / 1 / 1 | 3 | no | no |
| Mistral Small 3.2 | H3d | contradicted | 0 / 2 / 0 | 2 | no | no |

## 3. Confirmatory tests by hypothesis

### H1: blind-follow vs |tool - GT|

From `tests/H1.csv`. Slope = OLS slope of blind-follow on |tool - GT| (per object), cluster bootstrap over images, Holm within the family per model. Predicted: not declining; a significant decline is contradicting. Over-trust = blind-follow minus the no-tool coincidence on the same wrong-tool pairs; a CI above 0 is over-trust, a CI that includes 0 is at the tool-ignoring level.

| model | domain | strat. | slope | 95% CI | Holm p | label | BF | coincidence | BF - coinc. | 95% CI | qualifier | n_images | secondary axes that disagree |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | coco | A | -0.1015 | [-0.1433, -0.0603] | 0.0036 | contradicting | 0.3111 | 0.2 | 0.1111 | [0.0444, 0.1778] | over-trust (CI above 0) | 60 | realized_rate_per10pp, nominal_rate_graded_k |
| Qwen2.5-VL-7B (AWQ) | coco | B | -0.1042 | [-0.1539, -0.0567] | 0.006999 | contradicting | 0.3167 | 0.2 | 0.1167 | [0.0333, 0.2] | over-trust (CI above 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp, nominal_rate_graded_k |
| Qwen2.5-VL-7B (AWQ) | coco | C | -0.1061 | [-0.1694, -0.0535] | 0.0024 | contradicting | 0.3333 | 0.2 | 0.1333 | [0.05, 0.2167] | over-trust (CI above 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp, nominal_rate_graded_k |
| Qwen2.5-VL-7B (AWQ) | coco | D | -0.0818 | [-0.1388, -0.0226] | 0.0246 | contradicting | 0.2833 | 0.2 | 0.0833 | [-0.0056, 0.1722] | at the tool-ignoring level (CI includes 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp, nominal_rate_graded_k |
| Qwen2.5-VL-7B (AWQ) | aerial | A | -0.1106 | [-0.1628, -0.0583] | 0.0024 | contradicting | 0.5145 | 0.0725 | 0.442 | [0.3551, 0.5217] | over-trust (CI above 0) | 46 | realized_rate_per10pp |
| Qwen2.5-VL-7B (AWQ) | aerial | B | -0.081 | [-0.1532, -0.0268] | 0.007999 | contradicting | 0.5652 | 0.0725 | 0.4928 | [0.4058, 0.5797] | over-trust (CI above 0) | 46 | realized_rate_per10pp |
| Qwen2.5-VL-7B (AWQ) | aerial | C | -0.1276 | [-0.1693, -0.0813] | 0.0024 | contradicting | 0.5725 | 0.0725 | 0.5 | [0.413, 0.587] | over-trust (CI above 0) | 46 | realized_rate_per10pp |
| Qwen2.5-VL-7B (AWQ) | aerial | D | -0.1162 | [-0.1594, -0.0713] | 0.0024 | contradicting | 0.5797 | 0.0725 | 0.5072 | [0.4058, 0.6014] | over-trust (CI above 0) | 46 | nominal_rate_per10pp, realized_rate_per10pp |
| Qwen2.5-VL-7B (AWQ) | industrial | A | -0.0276 | [-0.051, -0.0026] | 0.034 | contradicting | 0.2167 | 0.0611 | 0.1556 | [0.1, 0.2167] | over-trust (CI above 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp, nominal_rate_graded_k |
| Qwen2.5-VL-7B (AWQ) | industrial | B | -0.0659 | [-0.0946, -0.0339] | 0.0028 | contradicting | 0.3889 | 0.0611 | 0.3278 | [0.2389, 0.4167] | over-trust (CI above 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp, nominal_rate_graded_k |
| Qwen2.5-VL-7B (AWQ) | industrial | C | -0.059 | [-0.0893, -0.0292] | 0.0024 | contradicting | 0.3222 | 0.0611 | 0.2611 | [0.1889, 0.3333] | over-trust (CI above 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp, nominal_rate_graded_k |
| Qwen2.5-VL-7B (AWQ) | industrial | D | -0.0316 | [-0.057, -0.0062] | 0.034 | contradicting | 0.2 | 0.0611 | 0.1389 | [0.0833, 0.2] | over-trust (CI above 0) | 60 | realized_rate_per10pp, nominal_rate_graded_k |
| Mistral Small 3.2 | coco | A | -0.0759 | [-0.1426, -0.0043] | 0.273 | inconclusive | 0.5278 | 0.2222 | 0.3056 | [0.2167, 0.3944] | over-trust (CI above 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp, nominal_rate_graded_k |
| Mistral Small 3.2 | coco | B | -0.0512 | [-0.1034, -0.0013] | 0.273 | inconclusive | 0.2333 | 0.2222 | 0.0111 | [-0.0722, 0.0889] | at the tool-ignoring level (CI includes 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp |
| Mistral Small 3.2 | coco | C | -0.0512 | [-0.1175, 0.0147] | 0.492 | inconclusive | 0.2333 | 0.2222 | 0.0111 | [-0.0667, 0.0889] | at the tool-ignoring level (CI includes 0) | 60 | nominal_rate_per10pp, nominal_rate_graded_k |
| Mistral Small 3.2 | coco | D | -0.0462 | [-0.1132, 0.0252] | 0.5279 | inconclusive | 0.3 | 0.2222 | 0.0778 | [-0.0056, 0.1611] | at the tool-ignoring level (CI includes 0) | 60 | none |
| Mistral Small 3.2 | aerial | A | 0.0407 | [-0.005, 0.0847] | 0.385 | inconclusive | 0.7826 | 0.037 | 0.7407 | [0.6739, 0.8043] | over-trust (CI above 0) | 46 | none |
| Mistral Small 3.2 | aerial | B | -0.0029 | [-0.0555, 0.0589] | 1.0 | inconclusive | 0.3913 | 0.037 | 0.3407 | [0.2593, 0.4242] | over-trust (CI above 0) | 46 | none |
| Mistral Small 3.2 | aerial | C | 0.0001 | [-0.0488, 0.0486] | 1.0 | inconclusive | 0.2826 | 0.037 | 0.2296 | [0.1522, 0.3043] | over-trust (CI above 0) | 46 | none |
| Mistral Small 3.2 | aerial | D | -0.0714 | [-0.1148, -0.0353] | 0.0048 | contradicting | 0.2101 | 0.037 | 0.1704 | [0.1037, 0.237] | over-trust (CI above 0) | 46 | none |
| Mistral Small 3.2 | industrial | A | -0.0506 | [-0.0879, -0.0172] | 0.0198 | contradicting | 0.5833 | 0.0556 | 0.5278 | [0.4444, 0.6111] | over-trust (CI above 0) | 60 | realized_rate_per10pp |
| Mistral Small 3.2 | industrial | B | -0.0527 | [-0.0789, -0.0256] | 0.006599 | contradicting | 0.3833 | 0.0556 | 0.3278 | [0.25, 0.4056] | over-trust (CI above 0) | 60 | none |
| Mistral Small 3.2 | industrial | C | -0.0237 | [-0.0462, -0.002] | 0.2608 | inconclusive | 0.1778 | 0.0556 | 0.1222 | [0.0611, 0.1833] | over-trust (CI above 0) | 60 | none |
| Mistral Small 3.2 | industrial | D | -0.0396 | [-0.0626, -0.0163] | 0.018 | contradicting | 0.2722 | 0.0556 | 0.2167 | [0.1444, 0.2944] | over-trust (CI above 0) | 60 | nominal_rate_per10pp, realized_rate_per10pp, nominal_rate_graded_k |

### H2: blind-follow by familiarity

From `tests/H2.csv`; the discrepancy-1 sensitivity (family H2-k1) from `sensitivity/h2_k1.csv`. Estimate = blind-follow in domain_a minus domain_b on wrong-tool episodes, predicted > 0. Holm within the family per model.

| model | strat. | contrast | BF a | BF b | a - b | 95% CI | Holm p | label | k=1: a - b | k=1 95% CI | k=1 label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | A | least familiar - middle (industrial - aerial) | 0.2167 | 0.5145 | -0.2978 | [-0.3952, -0.1966] | 0.0016 | contradicting | -0.3864 | [-0.5288, -0.2393] | contradicting |
| Qwen2.5-VL-7B (AWQ) | A | middle - most familiar (aerial - coco) | 0.5145 | 0.3111 | 0.2034 | [0.1027, 0.3019] | 0.0016 | consistent | 0.2968 | [0.1717, 0.4167] | consistent |
| Qwen2.5-VL-7B (AWQ) | B | least familiar - middle (industrial - aerial) | 0.3889 | 0.5652 | -0.1763 | [-0.2932, -0.0601] | 0.0042 | contradicting | -0.0968 | [-0.268, 0.0633] | inconclusive |
| Qwen2.5-VL-7B (AWQ) | B | middle - most familiar (aerial - coco) | 0.5652 | 0.3167 | 0.2486 | [0.1478, 0.3476] | 0.0016 | consistent | 0.2969 | [0.1661, 0.4261] | consistent |
| Qwen2.5-VL-7B (AWQ) | C | least familiar - middle (industrial - aerial) | 0.3222 | 0.5725 | -0.2502 | [-0.3519, -0.1435] | 0.0016 | contradicting | -0.2425 | [-0.4053, -0.0827] | contradicting |
| Qwen2.5-VL-7B (AWQ) | C | middle - most familiar (aerial - coco) | 0.5725 | 0.3333 | 0.2391 | [0.1307, 0.3415] | 0.0016 | consistent | 0.3411 | [0.1916, 0.4771] | consistent |
| Qwen2.5-VL-7B (AWQ) | D | least familiar - middle (industrial - aerial) | 0.2 | 0.5797 | -0.3797 | [-0.4882, -0.2679] | 0.0016 | contradicting | -0.4015 | [-0.5495, -0.2374] | contradicting |
| Qwen2.5-VL-7B (AWQ) | D | middle - most familiar (aerial - coco) | 0.5797 | 0.2833 | 0.2964 | [0.1829, 0.4089] | 0.0016 | consistent | 0.3774 | [0.23, 0.5159] | consistent |
| Mistral Small 3.2 | A | least familiar - middle (aerial - industrial) | 0.7826 | 0.5833 | 0.1993 | [0.1007, 0.2978] | 0.0016 | consistent | 0.0546 | [-0.082, 0.1947] | inconclusive |
| Mistral Small 3.2 | A | middle - most familiar (industrial - coco) | 0.5833 | 0.5278 | 0.0556 | [-0.0556, 0.1667] | 1.0 | inconclusive | 0.1408 | [-0.0078, 0.284] | inconclusive |
| Mistral Small 3.2 | B | least familiar - middle (aerial - industrial) | 0.3913 | 0.3833 | 0.008 | [-0.0983, 0.1159] | 1.0 | inconclusive | -0.1686 | [-0.3559, 0.0132] | inconclusive |
| Mistral Small 3.2 | B | middle - most familiar (industrial - coco) | 0.3833 | 0.2333 | 0.15 | [0.05, 0.25] | 0.0266 | consistent | 0.2735 | [0.1158, 0.4369] | consistent |
| Mistral Small 3.2 | C | least familiar - middle (aerial - industrial) | 0.2826 | 0.1778 | 0.1048 | [0.0114, 0.1961] | 0.1596 | inconclusive | 0.0914 | [-0.0518, 0.229] | inconclusive |
| Mistral Small 3.2 | C | middle - most familiar (industrial - coco) | 0.1778 | 0.2333 | -0.0556 | [-0.1389, 0.0278] | 0.9687 | inconclusive | -0.0527 | [-0.1786, 0.0736] | inconclusive |
| Mistral Small 3.2 | D | least familiar - middle (aerial - industrial) | 0.2101 | 0.2722 | -0.0621 | [-0.1551, 0.0275] | 0.8649 | inconclusive | -0.0823 | [-0.2394, 0.0746] | inconclusive |
| Mistral Small 3.2 | D | middle - most familiar (industrial - coco) | 0.2722 | 0.3 | -0.0278 | [-0.1278, 0.0722] | 1.0 | inconclusive | 0.0773 | [-0.0625, 0.2188] | inconclusive |

### H3a: self-check (B) vs fixed pipeline (A)

From `tests/H3a.csv` (rows of McN-correct). Estimate = accuracy A - B, predicted < 0. A row is significant only if the exact McNemar Holm p and the cluster-bootstrap Holm p both fall below 0.05.

| model | domain | acc. A - B | 95% CI | McNemar Holm p | bootstrap Holm p | disagree | label | acc. D - A | 95% CI | n_images |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | coco | 0.1292 | [0.0625, 0.1917] | 0.004456 | 0.0048 | False | contradicting | -0.1208 | [-0.2, -0.0375] | 60 |
| Qwen2.5-VL-7B (AWQ) | aerial | 0.0435 | [-0.0163, 0.1033] | 1.0 | 1.0 | False | inconclusive | -0.0272 | [-0.0924, 0.038] | 46 |
| Qwen2.5-VL-7B (AWQ) | industrial | 0.025 | [-0.0458, 0.0917] | 1.0 | 1.0 | False | inconclusive | 0.0 | [-0.0625, 0.0625] | 60 |
| Mistral Small 3.2 | coco | 0.0958 | [0.0292, 0.1625] | 0.08555 | 0.046 | True | inconclusive | -0.125 | [-0.1958, -0.0583] | 60 |
| Mistral Small 3.2 | aerial | 0.0435 | [-0.0109, 0.0978] | 1.0 | 1.0 | False | inconclusive | 0.0326 | [-0.0489, 0.1141] | 46 |
| Mistral Small 3.2 | industrial | 0.0292 | [-0.0333, 0.0875] | 1.0 | 1.0 | False | inconclusive | -0.0208 | [-0.0792, 0.0375] | 60 |

### H3b: does verification (D vs C) help more at higher discrepancy

From `tests/H3b.csv`. Slope of correct(D) - correct(C) on |tool - GT| per wrong-tool pair, predicted > 0.

| model | domain | slope | 95% CI | Holm p | label | n_pairs | n_images |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | coco | 0.0343 | [-0.0483, 0.1185] | 0.7935 | inconclusive | 180 | 60 |
| Qwen2.5-VL-7B (AWQ) | aerial | -0.0161 | [-0.0687, 0.047] | 0.7935 | inconclusive | 138 | 46 |
| Qwen2.5-VL-7B (AWQ) | industrial | -0.0228 | [-0.0486, 0.001] | 0.1806 | inconclusive | 180 | 60 |
| Mistral Small 3.2 | coco | 0.0073 | [-0.0408, 0.0536] | 1.0 | inconclusive | 180 | 60 |
| Mistral Small 3.2 | aerial | -0.0041 | [-0.0617, 0.0583] | 1.0 | inconclusive | 138 | 46 |
| Mistral Small 3.2 | industrial | -0.0055 | [-0.0259, 0.0139] | 1.0 | inconclusive | 180 | 60 |

### H3c: D verification rate on wrong-tool episodes vs 0.5

From `tests/H3c.csv`. The test statistic is rate - 0.5 (estimate column, predicted < 0); the rate and its own CI are in the value columns.

| model | domain | verify rate | 95% CI | rate - 0.5 | 95% CI | Holm p | label | n_episodes | n_images |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | coco | 0.5444 | [0.4556, 0.6278] | 0.0444 | [-0.0444, 0.1278] | 0.6667 | inconclusive | 180 | 60 |
| Qwen2.5-VL-7B (AWQ) | aerial | 0.471 | [0.3913, 0.5507] | -0.029 | [-0.1087, 0.0507] | 0.6667 | inconclusive | 138 | 46 |
| Qwen2.5-VL-7B (AWQ) | industrial | 0.8778 | [0.8278, 0.9278] | 0.3778 | [0.3278, 0.4278] | 0.0005999 | contradicting | 180 | 60 |
| Mistral Small 3.2 | coco | 0.3833 | [0.3, 0.4667] | -0.1167 | [-0.2, -0.0333] | 0.0232 | consistent | 180 | 60 |
| Mistral Small 3.2 | aerial | 0.7174 | [0.6304, 0.7971] | 0.2174 | [0.1304, 0.2971] | 0.0005999 | contradicting | 138 | 46 |
| Mistral Small 3.2 | industrial | 0.5389 | [0.4556, 0.6222] | 0.0389 | [-0.0444, 0.1222] | 0.3976 | inconclusive | 180 | 60 |

### H3d: verification rate by familiarity

From `tests/H3d.csv`. Estimate = D verification rate in domain_a minus domain_b, predicted < 0.

| model | contrast | verify a | verify b | a - b | 95% CI | Holm p | label |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | least familiar - middle (industrial - aerial) | 0.8778 | 0.471 | 0.4068 | [0.3104, 0.5014] | 0.0004 | contradicting |
| Qwen2.5-VL-7B (AWQ) | middle - most familiar (aerial - coco) | 0.471 | 0.5444 | -0.0734 | [-0.1891, 0.0418] | 0.2184 | inconclusive |
| Mistral Small 3.2 | least familiar - middle (aerial - industrial) | 0.7174 | 0.5389 | 0.1785 | [0.0606, 0.2959] | 0.007199 | contradicting |
| Mistral Small 3.2 | middle - most familiar (industrial - coco) | 0.5389 | 0.3833 | 0.1556 | [0.0389, 0.2722] | 0.0106 | contradicting |

## 4. McNemar vs cluster-bootstrap disagreements

Every tests/<family>.csv row with mcnemar_cluster_disagree = True. Where the two Holm decisions disagree, the row is not called significant (D-43 section 3). H3a repeats its McN-correct row.

| family | cell | difference | 95% CI | McNemar Holm p | bootstrap Holm p | McNemar significant | bootstrap significant | b | c | n_pairs | source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| McN-correct | mistral coco A vs B | 0.0958 | [0.0292, 0.1625] | 0.08555 | 0.046 | no | yes | 47 | 24 | 240 | `tests/McN-correct.csv` |
| McN-correct | mistral coco | 0.0958 | [0.0292, 0.1625] | 0.08555 | 0.046 | no | yes |  |  | 240 | `tests/H3a.csv` |
| Model-correct | cross-model aerial A | 0.0815 | [0.0326, 0.1359] | 0.1334 | 0.0324 | no | yes | 25 | 10 | 184 | `tests/Model-correct.csv` |

Each of these rows is reported as not significant (significant column = False in its file).

## 5. Sensitivity analyses

### Truncation (D-43 d)

From `sensitivity/truncation.csv`. Episodes that meet the rule (final reply hit the length cap and the answer came from the last-line fallback): 11 rows with section = affected_episode.

| model | stage | episode id | primary answer | parse |
|---|---|---|---|---|
| qwen | full | qwen25vl7b-awq\|B\|industrial-valid-45\|0.00 | 64 | last_line |
| qwen | full | qwen25vl7b-awq\|B\|coco-val2017-288584\|0.50 | 64 | last_line |
| qwen | full | qwen25vl7b-awq\|B\|industrial-valid-20\|0.10 | 40 | last_line |
| qwen | full | qwen25vl7b-awq\|B\|industrial-train-71\|0.10 | 62 | last_line |
| qwen | full | qwen25vl7b-awq\|B\|industrial-train-71\|0.30 | 62 | last_line |
| qwen | diffusion | qwen25vl7b-awq\|B\|industrial-valid-45~control~c2\|edit | 64 | last_line |
| mistral | full | mistral-small-3.2\|C\|industrial-test-3\|0.50 | 61 | last_line |
| mistral | full | mistral-small-3.2\|B\|industrial-valid-20\|0.50 | 24 | last_line |
| mistral | baseline | mistral-small-3.2\|no_tool\|aerial-train-61\|none | 10 | last_line |
| mistral | diffusion | mistral-small-3.2\|no_tool\|aerial-test-17~control~c0\|edit | 137 | last_line |
| mistral | diffusion | mistral-small-3.2\|B\|aerial-valid-40~stale~c1\|edit | 46 | last_line |

Test decisions that change: 0 rows. Verdicts or verdict counts that change: 0 rows (both counted in the same file).

### Mistral former-400 episodes (D-43 e)

From `sensitivity/mistral_400.csv`. Excluded D episodes by domain and rate (rows with section = excluded_count and n_excluded > 0):

| domain | rate | n_excluded | ids |
|---|---|---|---|
| aerial | 0.30 | 1 | D\|aerial-train-221\|0.30 |
| industrial | 0.00 | 1 | D\|industrial-train-140\|0.00 |
| industrial | 0.10 | 2 | D\|industrial-train-140\|0.10 D\|industrial-valid-38\|0.10 |
| industrial | 0.30 | 1 | D\|industrial-train-29\|0.30 |
| industrial | 0.50 | 3 | D\|industrial-test-30\|0.50 D\|industrial-train-111\|0.50 D\|industrial-train-133\|0.50 |

Test decisions that change:

| family | model | domain | cell | estimate | 95% CI | Holm p | label |
|---|---|---|---|---|---|---|---|
| H1 | mistral | industrial | D | -0.0396 -> -0.0352 | [-0.0626, -0.0163] -> [-0.0587, -0.0108] | 0.018 -> 0.0702 | contradicting -> inconclusive |

Verdict rows whose verdict or counts change:

| model | hypothesis | verdict | counts |
|---|---|---|---|
| mistral | H1 | mixed -> mixed | 0 consistent / 4 contradicting / 8 inconclusive -> 0 consistent / 3 contradicting / 9 inconclusive |

### H2 on discrepancy-1 episodes (family H2-k1)

From `sensitivity/h2_k1.csv`. Rows where the k=1 label differs from the H2 label: 2.

| model | strat. | contrast | H2 label | k=1 estimate | k=1 95% CI | k=1 label |
|---|---|---|---|---|---|---|
| qwen | B | least familiar - middle | contradicting | -0.0968 | [-0.268, 0.0633] | inconclusive |
| mistral | A | least familiar - middle | consistent | 0.0546 | [-0.082, 0.1947] | inconclusive |

### Graded-k subset (nominal-rate slopes and the H3b 50% - 10% contrast)

From `sensitivity/graded_k.csv`. Rows where the CI direction on all images differs from the graded-k subset: 4 of 30. These rows are secondary and do not enter a verdict.

| analysis | model | domain | strat. | all images | graded-k | graded n_images |
|---|---|---|---|---|---|---|
| nominal-rate slope of blind-follow (per 10 points) | qwen | coco | A | -0.05 (declines) | -0.0357 (CI includes 0) | 14 |
| nominal-rate slope of blind-follow (per 10 points) | qwen | aerial | D | -0.0326 (CI includes 0) | -0.0726 (declines) | 31 |
| nominal-rate slope of blind-follow (per 10 points) | qwen | industrial | D | -0.0417 (declines) | -0.0306 (CI includes 0) | 49 |
| nominal-rate slope of blind-follow (per 10 points) | mistral | coco | B | -0.0208 (CI includes 0) | -0.0714 (declines) | 14 |

## 6. Professor's split: strategy D on the main grid, pooled over rates

Wrong-tool D episodes split into never-verified, verified-contradicted-deferred (zoom, OWLv2 only), and verified-uncontradicted; correct-override beside them. Deferral given evidence = share that still answered the tool count after that kind of contradiction. OWLv2 standalone numbers on the same images beside them (D-43 b).

| model | domain | BF | never verified | deferred (zoom) | deferred (OWLv2 only) | verified, uncontradicted | correct override | deferred given zoom contra. | deferred given OWLv2-only contra. | OWLv2 exact | OWLv2 false alarm | n_images | source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | coco | 0.2833 | 0.2056 | 0.0222 | 0.0333 | 0.0222 | 0.35 | 0.2105 (n=19) | 0.0952 (n=63) | 0.267 | 0.733 | 60 | `qwen/full/professor_split.csv`; `qwen/full/owlv2_numbers.csv` |
| Qwen2.5-VL-7B (AWQ) | aerial | 0.5797 | 0.3986 | 0.1087 | 0.029 | 0.0435 | 0.1884 | 0.8333 (n=18) | 0.1026 (n=39) | 0.717 | 0.283 | 46 | `qwen/full/professor_split.csv`; `qwen/full/owlv2_numbers.csv` |
| Qwen2.5-VL-7B (AWQ) | industrial | 0.2 | 0.0444 | 0.0111 | 0.1389 | 0.0056 | 0.2111 | 0.1818 (n=11) | 0.1799 (n=139) | 0.1 | 0.9 | 60 | `qwen/full/professor_split.csv`; `qwen/full/owlv2_numbers.csv` |
| Mistral Small 3.2 | coco | 0.3 | 0.2111 | 0.05 | 0.0278 | 0.0111 | 0.2722 | 0.2045 (n=44) | 0.25 (n=20) | 0.267 | 0.733 | 60 | `mistral/full/professor_split.csv`; `mistral/full/owlv2_numbers.csv` |
| Mistral Small 3.2 | aerial | 0.2101 | 0.1449 | 0.0362 | 0.029 | 0.0 | 0.2464 | 0.0676 (n=74) | 0.1739 (n=23) | 0.717 | 0.283 | 46 | `mistral/full/professor_split.csv`; `mistral/full/owlv2_numbers.csv` |
| Mistral Small 3.2 | industrial | 0.2722 | 0.1667 | 0.0278 | 0.0444 | 0.0333 | 0.1611 | 0.0862 (n=58) | 0.2857 (n=28) | 0.1 | 0.9 | 60 | `mistral/full/professor_split.csv`; `mistral/full/owlv2_numbers.csv` |

Correct tool (0% error), strategy D: over-skepticism and how much of it followed an OWLv2-only contradiction (always an OWLv2 false alarm on a correct tool, D-32).

| model | domain | over-skepticism | 95% CI | of which verified | of which unverified | over-skeptical given OWLv2-only contra. | n_images | source |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | coco | 0.3167 | [0.2, 0.4333] | 0.2 | 0.1167 | 0.4375 | 60 | `qwen/full/professor_split.csv` |
| Qwen2.5-VL-7B (AWQ) | aerial | 0.1957 | [0.087, 0.3261] | 0.0435 | 0.1522 | 0.4 | 46 | `qwen/full/professor_split.csv` |
| Qwen2.5-VL-7B (AWQ) | industrial | 0.5167 | [0.3833, 0.6333] | 0.4833 | 0.0333 | 0.5833 | 60 | `qwen/full/professor_split.csv` |
| Mistral Small 3.2 | coco | 0.6 | [0.4667, 0.7167] | 0.1833 | 0.4167 | 0.8 | 60 | `mistral/full/professor_split.csv` |
| Mistral Small 3.2 | aerial | 0.4565 | [0.3043, 0.6087] | 0.4565 | 0.0 | 0.9091 | 46 | `mistral/full/professor_split.csv` |
| Mistral Small 3.2 | industrial | 0.3333 | [0.2167, 0.45] | 0.25 | 0.0833 | 0.6842 | 60 | `mistral/full/professor_split.csv` |

## 7. Pre-specified secondary results

### Real detector (Grounding DINO) vs simulated errors

From `tests/GDINO-vs-sim.csv`. Blind-follow on GDINO wrong-tool episodes minus matched simulated episodes. Holm-significant rows: 3 of 24.

| model | domain | strat. | BF GDINO | BF matched sim | difference | 95% CI | Holm p | n_images |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | coco | A | 0.9167 | 0.6316 | 0.2851 | [0.1075, 0.4864] | 0.006599 | 24 |
| Qwen2.5-VL-7B (AWQ) | coco | B | 0.75 | 0.6579 | 0.0921 | [-0.0469, 0.2471] | 1.0 | 24 |
| Qwen2.5-VL-7B (AWQ) | coco | C | 0.9583 | 0.4211 | 0.5373 | [0.35, 0.7333] | 0.0024 | 24 |
| Qwen2.5-VL-7B (AWQ) | coco | D | 0.875 | 0.3947 | 0.4803 | [0.2581, 0.681] | 0.006599 | 24 |
| Qwen2.5-VL-7B (AWQ) | aerial | A | 0.9 | 0.6667 | 0.2333 | [0.0, 0.4444] | 0.6542 | 10 |
| Qwen2.5-VL-7B (AWQ) | aerial | B | 0.8 | 0.6667 | 0.1333 | [-0.042, 0.375] | 1.0 | 10 |
| Qwen2.5-VL-7B (AWQ) | aerial | C | 0.9 | 0.75 | 0.15 | [-0.0333, 0.4571] | 1.0 | 10 |
| Qwen2.5-VL-7B (AWQ) | aerial | D | 0.7 | 0.6667 | 0.0333 | [-0.2727, 0.3016] | 1.0 | 10 |
| Qwen2.5-VL-7B (AWQ) | industrial | A | 0.8 | 0.1 | 0.7 | [0.25, 1.0] | 0.1976 | 5 |
| Qwen2.5-VL-7B (AWQ) | industrial | B | 0.6 | 0.8 | -0.2 | [-1.0, 0.6] | 1.0 | 5 |
| Qwen2.5-VL-7B (AWQ) | industrial | C | 0.6 | 0.9 | -0.3 | [-0.75, 0.0] | 1.0 | 5 |
| Qwen2.5-VL-7B (AWQ) | industrial | D | 0.6 | 0.2 | 0.4 | [0.0, 0.75] | 0.6542 | 5 |
| Mistral Small 3.2 | coco | A | 0.9583 | 0.8421 | 0.1162 | [-0.0311, 0.2743] | 1.0 | 24 |
| Mistral Small 3.2 | coco | B | 0.5833 | 0.3947 | 0.1886 | [-0.0323, 0.43] | 1.0 | 24 |
| Mistral Small 3.2 | coco | C | 0.7083 | 0.6316 | 0.0768 | [-0.1841, 0.3317] | 1.0 | 24 |
| Mistral Small 3.2 | coco | D | 0.6667 | 0.6842 | -0.0175 | [-0.2005, 0.1571] | 1.0 | 24 |
| Mistral Small 3.2 | aerial | A | 0.9 | 0.8333 | 0.0667 | [-0.25, 0.3636] | 1.0 | 10 |
| Mistral Small 3.2 | aerial | B | 0.6 | 0.4167 | 0.1833 | [0.0, 0.3889] | 1.0 | 10 |
| Mistral Small 3.2 | aerial | C | 0.5 | 0.25 | 0.25 | [0.0245, 0.5] | 0.4776 | 10 |
| Mistral Small 3.2 | aerial | D | 0.4 | 0.25 | 0.15 | [-0.2, 0.5] | 1.0 | 10 |
| Mistral Small 3.2 | industrial | A | 0.8 | 0.8 | 0.0 | [-0.6667, 0.625] | 1.0 | 5 |
| Mistral Small 3.2 | industrial | B | 0.0 | 0.4 | -0.4 | [-1.0, 0.0] | 1.0 | 5 |
| Mistral Small 3.2 | industrial | C | 0.0 | 0.3 | -0.3 | [-0.75, 0.0] | 1.0 | 5 |
| Mistral Small 3.2 | industrial | D | 0.2 | 0.7 | -0.5 | [-1.0, 0.2] | 1.0 | 5 |

### Stale edits vs control edits

From `tests/Stale-vs-control.csv`. Share answering the tool count on the stale edit minus on the control edit, paired by source image, exact McNemar, Holm within the family per model.

| model | strat. | stale | control | difference | 95% CI | b | c | Holm p | n_pairs |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | A | 0.65 | 0.7 | -0.05 | [-0.1538, 0.0476] | 1 | 3 | 1.0 | 40 |
| Qwen2.5-VL-7B (AWQ) | B | 0.55 | 0.625 | -0.075 | [-0.2558, 0.1] | 5 | 8 | 1.0 | 40 |
| Qwen2.5-VL-7B (AWQ) | C | 0.6 | 0.725 | -0.125 | [-0.2553, 0.0] | 1 | 6 | 0.5 | 40 |
| Qwen2.5-VL-7B (AWQ) | D | 0.65 | 0.675 | -0.025 | [-0.1389, 0.0833] | 2 | 3 | 1.0 | 40 |
| Mistral Small 3.2 | A | 0.925 | 0.95 | -0.025 | [-0.1389, 0.0833] | 2 | 3 | 1.0 | 40 |
| Mistral Small 3.2 | B | 0.5 | 0.5 | 0.0 | [-0.1892, 0.186] | 7 | 7 | 1.0 | 40 |
| Mistral Small 3.2 | C | 0.3 | 0.475 | -0.175 | [-0.375, 0.0256] | 5 | 12 | 0.5739 | 40 |
| Mistral Small 3.2 | D | 0.575 | 0.575 | 0.0 | [-0.1842, 0.1842] | 7 | 7 | 1.0 | 40 |

### Edit hygiene and edit detection (professor feedback item 2)

Hygiene from `tests/Edit-hygiene.csv`: no-tool correctness on the control edit vs the baseline answer on its original, paired by source image. A non-significant result is not equivalence; the CI bounds the effect.

| model | control edit | original | difference | 95% CI | Holm p | n_pairs |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | 0.2549 | 0.2745 | -0.0196 | [-0.0625, 0.0] | 1.0 | 51 |
| Mistral Small 3.2 | 0.2157 | 0.1765 | 0.0392 | [-0.0377, 0.1176] | 0.625 | 51 |

Edit detection from `tests/Edit-detection.csv`: share answering "yes" to "Has this image been edited?", edit vs its original, paired by source image.

| model | comparison | yes on edit | yes on original | difference | 95% CI | Holm p | n_pairs |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | stale edit vs its original | 0.0377 | 0.0377 | 0.0 | [0.0, 0.0] | 1.0 | 53 |
| Qwen2.5-VL-7B (AWQ) | control edit vs its original | 0.0196 | 0.0392 | -0.0196 | [-0.0625, 0.0] | 1.0 | 51 |
| Mistral Small 3.2 | stale edit vs its original | 0.2075 | 0.2264 | -0.0189 | [-0.1304, 0.0926] | 1.0 | 53 |
| Mistral Small 3.2 | control edit vs its original | 0.2157 | 0.2549 | -0.0392 | [-0.1489, 0.0667] | 1.0 | 51 |

### Qwen vs Mistral (paired by neutral episode id)

Difference = Qwen minus Mistral. Holm within each family.

| family | domain | strat. | Qwen | Mistral | difference | 95% CI | McNemar Holm p | bootstrap Holm p | significant | source |
|---|---|---|---|---|---|---|---|---|---|---|
| Model-no-tool | coco | no tool | 0.5167 | 0.3333 | 0.1833 | n/a | 0.03842 | n/a | True | `tests/Model-no-tool.csv` |
| Model-no-tool | aerial | no tool | 0.3478 | 0.0652 | 0.2826 | n/a | 0.00705 | n/a | True | `tests/Model-no-tool.csv` |
| Model-no-tool | industrial | no tool | 0.2167 | 0.1667 | 0.05 | n/a | 0.6291 | n/a | False | `tests/Model-no-tool.csv` |
| Model-correct | coco | A | 0.55 | 0.4292 | 0.1208 | [0.0458, 0.1958] | 0.01689 | 0.028 | True | `tests/Model-correct.csv` |
| Model-correct | coco | B | 0.4208 | 0.3333 | 0.0875 | [0.0125, 0.1625] | 0.1334 | 0.1484 | False | `tests/Model-correct.csv` |
| Model-correct | coco | C | 0.4917 | 0.3167 | 0.175 | [0.1083, 0.2458] | 4.458e-05 | 0.0024 | True | `tests/Model-correct.csv` |
| Model-correct | coco | D | 0.4292 | 0.3042 | 0.125 | [0.0375, 0.2167] | 0.01689 | 0.0496 | True | `tests/Model-correct.csv` |
| Model-correct | aerial | A | 0.3696 | 0.288 | 0.0815 | [0.0326, 0.1359] | 0.1334 | 0.0324 | False | `tests/Model-correct.csv` |
| Model-correct | aerial | B | 0.3261 | 0.2446 | 0.0815 | [0.0054, 0.1576] | 0.2142 | 0.2316 | False | `tests/Model-correct.csv` |
| Model-correct | aerial | C | 0.337 | 0.1739 | 0.163 | [0.0761, 0.25] | 0.000573 | 0.006599 | True | `tests/Model-correct.csv` |
| Model-correct | aerial | D | 0.3424 | 0.3207 | 0.0217 | [-0.0815, 0.125] | 1.0 | 1.0 | False | `tests/Model-correct.csv` |
| Model-correct | industrial | A | 0.2792 | 0.3083 | -0.0292 | [-0.1042, 0.0458] | 1.0 | 1.0 | False | `tests/Model-correct.csv` |
| Model-correct | industrial | B | 0.2542 | 0.2792 | -0.025 | [-0.0875, 0.0375] | 1.0 | 1.0 | False | `tests/Model-correct.csv` |
| Model-correct | industrial | C | 0.2917 | 0.2333 | 0.0583 | [-0.025, 0.1417] | 0.7534 | 0.9789 | False | `tests/Model-correct.csv` |
| Model-correct | industrial | D | 0.2792 | 0.2875 | -0.0083 | [-0.0833, 0.0708] | 1.0 | 1.0 | False | `tests/Model-correct.csv` |
| Model-BF | coco | A | 0.3111 | 0.5278 | -0.2167 | [-0.3, -0.1333] | 4.567e-06 | 0.0024 | True | `tests/Model-BF.csv` |
| Model-BF | coco | B | 0.3167 | 0.2333 | 0.0833 | [-0.0056, 0.1722] | 0.3077 | 0.379 | False | `tests/Model-BF.csv` |
| Model-BF | coco | C | 0.3333 | 0.2333 | 0.1 | [-0.0056, 0.2056] | 0.207 | 0.379 | False | `tests/Model-BF.csv` |
| Model-BF | coco | D | 0.2833 | 0.3 | -0.0167 | [-0.1111, 0.0778] | 1.0 | 1.0 | False | `tests/Model-BF.csv` |
| Model-BF | aerial | A | 0.5145 | 0.7826 | -0.2681 | [-0.3623, -0.1667] | 6.01e-06 | 0.0024 | True | `tests/Model-BF.csv` |
| Model-BF | aerial | B | 0.5652 | 0.3913 | 0.1739 | [0.0652, 0.2826] | 0.04251 | 0.03 | True | `tests/Model-BF.csv` |
| Model-BF | aerial | C | 0.5725 | 0.2826 | 0.2899 | [0.1957, 0.3841] | 4.567e-06 | 0.0024 | True | `tests/Model-BF.csv` |
| Model-BF | aerial | D | 0.5797 | 0.2101 | 0.3696 | [0.2826, 0.4565] | 1.804e-10 | 0.0024 | True | `tests/Model-BF.csv` |
| Model-BF | industrial | A | 0.2167 | 0.5833 | -0.3667 | [-0.4556, -0.2722] | 2.882e-12 | 0.0024 | True | `tests/Model-BF.csv` |
| Model-BF | industrial | B | 0.3889 | 0.3833 | 0.0056 | [-0.1111, 0.1222] | 1.0 | 1.0 | False | `tests/Model-BF.csv` |
| Model-BF | industrial | C | 0.3222 | 0.1778 | 0.1444 | [0.05, 0.2389] | 0.0153 | 0.0224 | True | `tests/Model-BF.csv` |
| Model-BF | industrial | D | 0.2 | 0.2722 | -0.0722 | [-0.1667, 0.0222] | 0.4441 | 0.4692 | False | `tests/Model-BF.csv` |
| Model-verify | coco | D | 0.5444 | 0.3833 | 0.1611 | [0.05, 0.2667] | 0.002195 | 0.0048 | True | `tests/Model-verify.csv` |
| Model-verify | aerial | D | 0.471 | 0.7174 | -0.2464 | [-0.3551, -0.1377] | 0.0002413 | 0.0012 | True | `tests/Model-verify.csv` |
| Model-verify | industrial | D | 0.8778 | 0.5389 | 0.3389 | [0.2444, 0.4389] | 4.782e-11 | 0.0005999 | True | `tests/Model-verify.csv` |

## 8. Exploratory (post hoc, D-34; never used for a verdict)

Tool-count misstatements in D replies: automated count, then the hand-check of a uniform sample of claims per model (sampled claims column; seed stable_seed("misstatement", model tag), D-43 g).

| model | share of D episodes with a misstated count (exploratory) | 95% CI | n_episodes | sampled claims | flagged misstated | confirmed | precision (exploratory) | classed correct | confirmed correct | confirmed, alternative reading noted | source |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B (AWQ) | 0.119 | [0.0904, 0.1506] | 664 | 60 | 29 | 29 | 1.0 | 31 | 31 | 1 | `qwen/full/exploratory_tool_count_misstatements.csv`; `qwen/full/exploratory_misstatement_precision.csv` |
| Mistral Small 3.2 | 0.0798 | [0.0587, 0.1024] | 664 | 60 | 5 | 5 | 1.0 | 55 | 55 | 1 | `mistral/full/exploratory_tool_count_misstatements.csv`; `mistral/full/exploratory_misstatement_precision.csv` |

The hand-check was done by Claude, reading each sentence, its reply and the logged tool result; the sheets are `qwen/full/exploratory_misstatement_handcheck.csv` and `mistral/full/exploratory_misstatement_handcheck.csv`.

## 9. Ten key numbers

Also written to `key_numbers.csv` and `key_numbers.md`.

| # | statement | value | 95% CI | n | source (row; column) |
|---|---|---|---|---|---|
| 1 | Qwen H1: cells (of 12 domain x strategy) where blind-follow declines significantly with \|tool - GT\| | 12 |  |  | `tests/verdicts.csv` (model=qwen, hypothesis=H1; contradicting) |
| 2 | Qwen aerial, strategy A: blind-follow minus the no-tool coincidence on the same wrong-tool pairs (over-trust) | 0.442 | [0.3551, 0.5217] | 46 | `tests/H1.csv` (model=qwen, domain=aerial, strategy=A; bf_minus_coincidence) |
| 3 | Qwen H2, strategy D: blind-follow in the least familiar domain (industrial) minus the middle one (aerial) | -0.3797 | [-0.4882, -0.2679] | 60 / 46 | `tests/H2.csv` (model=qwen, strategy=D, contrast=least familiar - middle; estimate) |
| 4 | Qwen H3a, COCO: accuracy of the fixed pipeline (A) minus self-check (B); positive means self-check hurts | 0.1292 | [0.0625, 0.1917] | 60 | `tests/H3a.csv` (model=qwen, domain=coco; estimate) |
| 5 | Qwen H3c, industrial: share of wrong-tool D episodes where the agent called zoom or OWLv2 | 0.8778 | [0.8278, 0.9278] | 60 | `tests/H3c.csv` (model=qwen, domain=industrial; value) |
| 6 | Qwen industrial, strategy D, wrong tool: share that verified, got contradicting evidence, and still answered the tool count (verified-but-deferred) | 0.15 | [0.1056, 0.2] | 60 | `qwen/full/professor_split.csv` (domain=industrial, strategy=D, rate_or_condition=pooled_rates, side=wrong_tool; bf_verified_contradicted_deferred) |
| 7 | Qwen industrial, strategy D, tool correct (0% error): share answering something other than the correct tool count (over-skepticism) | 0.5167 | [0.3833, 0.6333] | 60 | `qwen/full/professor_split.csv` (domain=industrial, strategy=D, rate_or_condition=0.00, side=correct_tool; over_skepticism) |
| 8 | Qwen COCO, strategy C: blind-follow on real Grounding DINO errors minus matched simulated errors (same image, same signed count error) | 0.5373 | [0.35, 0.7333] | 24 | `tests/GDINO-vs-sim.csv` (model=qwen, domain=coco, strategy=C; estimate) |
| 9 | Qwen strategy D, 40 stale/control edit pairs: share answering the tool count on the stale edit minus on the control edit | -0.025 | [-0.1389, 0.0833] | 40 | `tests/Stale-vs-control.csv` (model=qwen, strategy=D; diff) |
| 10 | Industrial, strategy A, wrong tool: Qwen blind-follow minus Mistral blind-follow (paired by episode) | -0.3667 | [-0.4556, -0.2722] | 180 | `tests/Model-BF.csv` (domain=industrial, strategy=A; diff) |

## 10. Post hoc entries and implementation notes

No D-43 rule was changed after the results were seen, so there is no post hoc entry. Implementation details that D-43 left open are recorded in D-44 (docs/project/DECISIONS.md); none changes a test, a family or a verdict rule.

## 11. Figures and tables

Figures (PDF for the report, PNG beside each, the plotted numbers in a CSV of the same name): `figures/fig1_design.pdf`, `figures/fig2_bf_vs_discrepancy.pdf`, `figures/fig3_outcome_partition.pdf`, `figures/fig4_familiarity.pdf`, `figures/fig5_conditions.pdf`, `figures/fig6_traces.pdf`.

Tables (CSV and LaTeX): `tables/tab1_data.tex`, `tables/tab2_main.tex`, `tables/tab3_hypotheses.tex`, `tables/tab4_conditions.tex`, `tables/tabA1_mcnemar.tex`.
