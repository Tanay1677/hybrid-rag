# Experiment 1: retrieval mode

Generation metrics only for dense (the baseline) and hybrid+rerank (the system); see docs/plans/F6-eval.md. Latency includes free-tier rate-limit waits: read the median, not p95.

| Metric | dense | sparse | hybrid | hybrid+rerank |
|---|---|---|---|---|
| recall@5 | 0.762 | 0.637 | 0.762 | 0.762 |
| MRR | 0.67 | 0.593 | 0.667 | 0.745 |
| recall@5 lookup | 0.9 | 0.9 | 0.95 | 0.95 |
| recall@5 multihop | 0.625 | 0.583 | 0.583 | 0.625 |
| recall@5 ambiguous | 0.625 | 0.062 | 0.562 | 0.5 |
| correctness (1-5) | 4.225 | – | – | 4.45 |
| faithfulness | 0.961 | – | – | 0.991 |
| citation accuracy | 0.986 | – | – | 1.0 |
| abstention accuracy | 1.0 | – | – | 1.0 |
| false abstention | 0.05 | – | – | 0.05 |
| median latency s (uncached) | 3.49 | – | – | 7.23 |
| p95 latency s (uncached) | 195.48 | – | – | 23.14 |
| tokens (uncached) | {'gemini-3.5-flash-lite': 48555, 'openai/gpt-oss-120b': 22833} | – | – | {'gemini-3.5-flash-lite': 44595, 'openai/gpt-oss-120b': 23204} |
