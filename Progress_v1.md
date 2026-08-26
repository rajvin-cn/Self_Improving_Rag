# Progress v1 — Self-Improving RAG Loop

## Done
- `PLAN_SELF_IMPROVING.md` — full plan with architecture, phases, learning map
- `main.py` — CLI entry point running full pipeline end-to-end
- `ingest.py` — one-time ingestion with versioned Chroma collections
- `config.py` — all settings, thresholds, prices, book paths
- `requirements.txt` — 6 dependencies (openai, tiktoken, chromadb, langgraph, python-dotenv, numpy)
- `embeddings.py` — EmbeddingClient (EURI API)
- `vector_store.py` — ChromaStore with versioned collections
- `chunking/strategies/` — 3 strategies: fixed_size, recursive_split, semantic
- `agents/state.py` — RunState TypedDict + initial_state()
- `agents/graph.py` — LangGraph assembly + conditional edges
- `agents/evaluator.py` — mini-RAGAS judges (faithfulness, relevance, correctness)
- `agents/diagnoser.py` — rule cascade F-01..F-04
- `agents/improver.py` — _VARIANT_PLAYBOOK + _apply_delta + winner selection
- `agents/optimizer.py` — run_optimization_loop with stop conditions
- `lessons/00-pipeline-basics.html` — 4-step pipeline overview
- `lessons/01-chunking-strategies.html` — 3 chunkers with input/output examples
- `lessons/02-embeddings.html` — EmbeddingClient, ChromaStore, drift awareness
- `lessons/03-retrieval.html` — retrieval metrics, keyword-based scoring, keyword vs chunk IDs
- `assets/style.css` — lesson styling
- `ground_truth.py` — 6 test queries with expected answers + keywords
- `plan_summary.md` — condensed overview of the full project

## In Progress
- Running full optimization loop with stop conditions
- Fine-tuning thresholds and iteration behavior

## Next Steps
- Run full optimization loop with baseline → trials → stop conditions
- Phase 6 (quality drift via runs_history.jsonl) if needed
- Add more ground truth queries if needed
- LangGraph vs plain Python agent orchestration decision

## Key Decisions
- LangGraph for architecture fidelity; plain Python for fast iteration; both verified
- 3 chunking strategies; semantic requires embedding calls (costlier)
- Keyword-based retrieval metrics (strategy-agnostic, version-agnostic)
- 3 separate LLM calls for faithfulness, relevance, correctness
- tiktoken token counts × price constants (gpt-4o-mini: $0.15/1M input, $0.60/1M output)
- HITL gate: 0.70–0.85 band triggers interrupt(); <0.50 faithfulness triggers hard veto
- Versioning: immutable vN collections (`rag_vN_<strategy>_<size>`); each trial gets new version
- Cost accounting: tiktoken × price constants; never fabricated; shown in optimizer report

## Critical Path
1. `python ingest.py` — ingest book → versioned Chroma collection
2. `python main.py "query"` — runs full pipeline → prints scored results
3. `python main.py "another query"` — runs again with same indexed data
4. `python main.py "custom query" --strategy recursive --size 128 --version v2` — tries new config
5. Pipeline runs, scores compare, optimizer loop decides: keep, retry, or stop

## Critical Path (2)
1. `python main.py "How do embeddings represent meaning?"` — first run, benchmark
2. `python main.py "What is tokenization?"` — second run, compare to baseline
3. `python main.py "What is tokenization?"` — after config change, compare score
4. `python main.py` — runs until stop condition met (target, max iterations, or plateau)

## Critical Context
- No LangGraph checkpointer needed (no HITL email flows)
- No MLflow, Prometheus, Postgres, batch eval, notification flows
- No PII redaction, prompt-injection guards, cost-limit guards
- No audit logs, no audit trails, no multi-tenancy
- The loop mechanics are the core learning objective, not production readiness
- The anchor point is the unified score formula matching AutoRAG's v1.2 formula