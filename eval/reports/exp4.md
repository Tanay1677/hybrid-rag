# Experiment 4: abstention thresholds (re-scored from exp1 hybrid+rerank, no LLM calls)

**Best `abstain_threshold`: 0.5** (balanced accuracy 0.975). Tied range 0.4-0.55; picking its middle. Only 10 no-answer items, so accuracy moves in steps of 0.1.

| threshold | abstention accuracy | false abstention | balanced |
|---|---|---|---|
| 0.0 | 0.4 | 0.0 | 0.7 |
| 0.05 | 0.5 | 0.0 | 0.75 |
| 0.1 | 0.5 | 0.025 | 0.738 |
| 0.15 | 0.5 | 0.025 | 0.738 |
| 0.2 | 0.5 | 0.025 | 0.738 |
| 0.25 | 0.6 | 0.025 | 0.788 |
| 0.3 | 0.6 | 0.025 | 0.788 |
| 0.35 | 0.9 | 0.025 | 0.938 |
| 0.4 | 1.0 | 0.05 | 0.975 |
| 0.45 | 1.0 | 0.05 | 0.975 |
| 0.5 | 1.0 | 0.05 | 0.975 |
| 0.55 | 1.0 | 0.05 | 0.975 |
| 0.6 | 1.0 | 0.075 | 0.963 |
| 0.65 | 1.0 | 0.075 | 0.963 |
| 0.7 | 1.0 | 0.075 | 0.963 |
| 0.75 | 1.0 | 0.075 | 0.963 |
| 0.8 | 1.0 | 0.1 | 0.95 |
| 0.85 | 1.0 | 0.1 | 0.95 |
| 0.9 | 1.0 | 0.175 | 0.912 |
| 0.95 | 1.0 | 0.225 | 0.887 |
| 1.0 | 1.0 | 1.0 | 0.5 |

## `context_min_score` (top rerank score below it = skip the LLM)
Only values >= the current 0.02 are fully informative: items skipped at the current value were never generated.

| context_min_score | answerable skipped | noanswer skipped |
|---|---|---|
| 0.005 | 0 | 3 |
| 0.01 | 0 | 4 |
| 0.02 | 0 | 4 |
| 0.05 | 2 | 4 |
| 0.1 | 2 | 4 |
| 0.2 | 2 | 5 |
| 0.3 | 2 | 5 |
| 0.5 | 3 | 5 |
