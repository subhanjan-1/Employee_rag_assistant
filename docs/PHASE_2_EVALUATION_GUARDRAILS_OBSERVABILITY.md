# Phase 2 — implement after these topics are taught

## Evaluation
Create a human-reviewed golden dataset with questions, reference answers/facts and relevant chunk IDs. Measure Precision@K, Recall@K, MRR, MAP and NDCG. Use RAGAS for context precision/recall, faithfulness, answer relevancy and correctness. Use BERTScore as a semantic signal, not proof of truth. Add deterministic checks for amounts, dates and identifiers. Freeze a baseline for regression tests.

## Guardrails
Validate input size/shape; treat retrieved documents as untrusted data; resist prompt injection; require evidence-backed answers and abstain when evidence is missing; validate output/source structure; avoid leaking secrets or unnecessary personal information.

## Observability
Trace question -> retrieval -> prompt -> model -> response. Record latency, token usage, errors and estimated cost. Record model, prompt, retriever, corpus and chunking versions. Use LangSmith or an approved alternative only after reviewing data handling. Do not log API keys or unrestricted chat history.

## Regression
Re-run the same frozen questions after changes to embedding model, chunking, documents, retriever, reranker, prompt or LLM. Compare aggregate scores and per-question failures. Version the corpus and review labels when chunking or source content changes.
