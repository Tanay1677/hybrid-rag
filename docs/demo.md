# Demo script (under 4 minutes)

**Before recording:** run `docker compose up` until the dashboard loads at http://localhost:8501. Have http://localhost:8000/docs open in a second tab. Ask each question once beforehand so its answers are cached and the timing holds.

| Time | Do | Say |
|---|---|---|
| 0:00 | Show the results table at the top of the README. | "This is a RAG system over the FastAPI docs, measured on 50 questions. Hybrid plus rerank reaches 99% faithfulness and 100% citation accuracy, against 96% and 99% for dense-only. It ties on recall at 76%, and that misses my 85% target. I'll come back to why." |
| 0:30 | In `/docs`, open `POST /v1/ingest` and click **Try it out**, choose a short `.md` file and click **Execute**. Then run `GET /v1/documents`. | "New documents go through one write path into both the vector store and the keyword index, so the two can't drift apart." |
| 1:00 | Dashboard, verify off. Ask **How do I enable CORS?** | "An easy lookup, and both modes answer. Compare the two composite scores." They vary between generations: dense-only scored 0.65 in one run and 1.0 in another. Open a citation expander. "Every `[n]` opens the exact passage." |
| 1:40 | Ask **I have /users/me and /users/{user_id} routes and /users/me never gets hit. Why?** | "A user describing a symptom. In the eval, dense-only missed this section and abstained, while hybrid had it at rank 1." Point at the ranked-chunks table and the dense and sparse columns. |
| 2:20 | Ask **How do I publish to a Kafka topic from an endpoint?** | "The docs don't cover Kafka. It abstains instead of inventing an answer. It did this on all 10 no-answer questions." |
| 2:45 | Turn **Verify citations** on. Ask **Can my background task keep using the database session from a yield dependency?** | "With verification on, a second model from a different family checks each claim against its passage. A ✗ marks a citation that didn't hold up." See the note below. |
| 3:20 | Back to the README's "How far to trust these numbers". | "Recall misses on multi-hop and ambiguous questions, where the second section doesn't reach the top 5. I didn't tune against the test set, because that would only flatter the number. The next step is a held-out set, and a reviewer who didn't help write the questions." |

**Note on the verification step.** A ✗ only appears when the generator actually makes an unsupported claim, and that's rare. This question produced one in the dense-only run of the eval, but a fresh generation may not. If every citation shows ✓, say so and show `eval/reports/judge-check.md` instead: the judge rejected all 6 deliberately mismatched passages.
