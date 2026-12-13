# Key numbers

Ten numbers the report leads with. Each is one cell of one CSV under results/final/, copied as stored. The n column is n_images (industrial / aerial for the H2 contrast), or n_pairs where the row is a paired test between models or edits.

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
