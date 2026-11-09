# F10 plan: Polish (case study and demo)

Status: built 2026-11-09 · Spec: `docs/spec.md` § Portfolio framing, Phase 6 · Uses: F6 reports, F9 stack

## Context
The spec wants the case study to lead with numbers, backed by the hybrid vs dense-only table and the chunking comparison, plus a demo under 4 minutes. F1 to F9 are done, so what's left is writing that up honestly.

## Files
- `README.md` (new): the numbers first, then how to run it, how it works, and its limits.
- `docs/demo.md` (new): a timed script of under 4 minutes.
- `docs/spec.md`: one note at the top pointing to the README's list of differences. The spec's stack table stays as the original proposal.

## Rules for the write-up
- Every number comes from `eval/reports/` or the F9 verification, not from memory.
- Say where the headline claim fails: hybrid + rerank **ties** dense-only on recall@5 and misses the 0.85 target.
- State that the golden set was not independently reviewed.
- Don't quote p95 latency as a result. Free-tier waits make it meaningless.

## Not building
- Stretch items S-1 to S-5.
- Tuning retrieval against the golden set to reach 0.85. Tuning on the test set would make the number meaningless; it needs a held-out set first.
- A recorded video. That has to be done by a person.

## Result
- Each demo question was run against the live API on 2026-11-09. "/users/me" abstains in dense-only (composite 0.40) and answers in hybrid (0.98). Kafka abstains in both. The background-task question shows a failed citation in dense-only with verify on.
- That failed citation came from the local LLM cache, so `docs/demo.md` keeps a fallback for a fresh generation that verifies cleanly.
- Not done: recording the demo video, and an independent review of the golden set.
