# Retrieval error analysis

Hybrid retrieval (BM25 + bge-small, RRF k=60) on the 60 answerable questions, FastAPI 0.167.0 docs, 10 Dec 2026. Hybrid ranks the correct page first for 44 of 60 questions (Hit@1 0.733). This file sorts the other 16 by cause, so the next change targets the biggest bucket and not the most memorable example.

Reproduce: `python scripts/eval_retrieval.py --modes bm25 dense hybrid --dump results.json`, then list the questions where `scores.hybrid["hit@1"] == 0`.

## Where the 16 rank-1 misses come from

| Cause | Count | Hybrid MRR on these | Examples |
|---|---|---|---|
| 1. Fusion demotes a retriever that was right | 6 | 0.25–0.50 | BM25 had it 1st: HTML form fields, shared DB session logic, closing a DB connection. Dense had it 1st: current user, writing tests, async vs def. |
| 2. A neighbouring page wins, both retrievers agree | 5 | 0.17–0.50 | "custom header on the response" → `custom-response.md`; "turn off /docs in production" → `custom-docs-ui-assets.md`; "mount a Flask app" → `sub-applications.md` |
| 3. Pointer page outranks the page it points to | 2 | 0.33–0.50 | `how-to/general.md` is a list of "for X, read page Y" links, so it matches the question's words with no content. Docs title/version, tags and summary. |
| 4. Label arguably too narrow | 2 | 0.33–0.50 | "Run code after returning a response" → middleware ranks first, and middleware *can* do that. "Frontend on another domain" → security first steps, which discusses frontends. |
| 5. Vocabulary gap, both retrievers miss | 1 | 0.00 | "Run a token check on every single route" → `global-dependencies.md`. The question never says "dependency", and the page never says "token check". |

## What this rules in and out

- **Weighted RRF won't help.** Cause 1 is split evenly: BM25 was right and dense wrong in 3 cases, and the reverse in 3. Favouring either retriever trades one set of misses for the other. The real fix is a better tie-breaker for the fused top few. On paper that's a reranker's job, but the general-purpose MS MARCO cross-encoder made Hit@1 worse (0.667). **Tested since:** four cross-encoders (`scripts/compare_rerankers.py`: MiniLM, mxbai-base, bge-reranker-v2-m3, bge-reranker-base) all lowered Hit@1, and bge-reranker-base was significantly worse on MRR (−0.089, 95% CI [−0.167, −0.009]). Off-the-shelf reranking is ruled out for this corpus.
- **Pointer pages (cause 3) have a cheap, principled fix:** when a retrieved chunk is mostly links into the corpus, swap in or add the linked section. It shouldn't be tuned by hand against these two questions. It needs its own held-out check, because `general.md` is one page and fixing it could easily overfit.
- **Labels (cause 4) need a human decision,** not a model one. If middleware is an acceptable answer to "run code after returning a response", the label should list both pages. Recall@k already handles multi-page labels. These were left unchanged so as not to edit labels after seeing the results.
- **Cause 5 is what dense retrieval exists for, and it still fails.** A larger embedding model, or query expansion ("token check on every route" → "dependency applied to all path operations"), are the candidates. Query expansion costs an LLM call per query, so it must earn that latency in the eval.

## Effect on answers

In 14 of the 16, the right page is still in the top 5. Only two fall out: "custom header on the response" (rank 6) and the cause 5 question (not retrieved at all). The answerer reads the top 5 chunks, so most rank-1 errors still put the right page in front of the model. Hit@5 (0.967) matters more for answer quality than Hit@1. The answer-level eval (`scripts/eval_answers.py`) confirms this by checking whether faithfulness or citation precision drop on exactly these questions.
