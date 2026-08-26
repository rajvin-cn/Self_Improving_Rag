# PLAN — Self-Improving RAG (Learning Project)

> Goal: recreate the **core essence** of AutoRAG's self-improvement loop
> (evaluate → diagnose → improve → optimize) in this simple RAG project,
> using LangGraph, to *understand the loop mechanics* — not to replicate
> AutoRAG's scale.
>
> Every design decision here is annotated with its origin in the AutoRAG
> project (`PROJECT-6-AutoRAG-Architect`) — see the Learning Map (§8).

---

## 1. Scope

### In scope (the loop's control flow)
- LangGraph pipeline graph with conditional routing
- Evaluator agent (mini-RAGAS judges + unified score + faithfulness veto)
- Diagnoser agent (rule-cascade failure taxonomy F-01..F-04)
- Improver agent (variant playbook, config deltas)
- Optimizer loop (baseline → trials → honest diffs → stop conditions)
- HITL gate via LangGraph `interrupt()` for the gray score band
- Versioned ingestion (immutable vN collections per config variant)

### Explicitly EXCLUDED (operational plumbing, not core)
- ECS/Fargate deploys, ALB canary, rollback automation
- MLflow, Prometheus, Grafana, alert rules
- PII redaction, prompt-injection guardrails, cost-limit guardrails
- Postgres persistence, multi-tenancy, audit logs
- Batch-eval service, golden-question datasets lifecycle
- Email/phone notifications for approvals

---

## 2. Architecture

Two-graph design — mirrors AutoRAG's real split between "propose" (graph)
and "verify" (optimizer service):

```
GRAPH A — pipeline graph (ONE evaluation attempt)
─────────────────────────────────────────────────────────────
START → ingestion ──► retrieve ──► generate ──► evaluate
        (chunks per                       │
         variant_config)                  │ conditional edge:
                                          │
        ┌─────────────────────────────────┼──────────────────┐
        ▼                                 ▼                  ▼
  unified_score ≥ 0.85          0.70 ≤ score < 0.85    score < 0.70
  AND faithfulness ≥ floor            │                      │
        │                             ▼                      ▼
        ▼                        HITL node              retries < 3?
       END                       interrupt()           ├ yes → diagnoser
                            (resume: approve/      │         → improver → END
                             reject via CLI)       └ no  → END
                                 │
                                 ▼ (approved)
                               END

  VETO (any band): faithfulness < 0.5 → BLOCKED, deployment refused
                   regardless of unified_score. Score still returned so
                   diagnoser can classify it (F-03).
```

```
OPTIMIZER LOOP — plain Python function (NOT a graph)
─────────────────────────────────────────────────────────────
baseline = invoke(GraphA, active_config, version="v1")   # REAL run
history = [baseline]

for iteration in 1..max_iterations(3):
    prev = history[-1]

    # stop checks FIRST (order matters — safety before success)
    if prev.faithfulness < FAITH_FLOOR:  stop("blocked_faithfulness")
    if prev.unified_score >= TARGET:     stop("target_reached")
    if prev in [0.70, 0.85):             stop("hitl_required")
    if prev has no improver winner:      stop("no_candidates")

    winner = prev.improver_candidates.winner     # from state, never invented
    new_version = f"v{iteration+1}"               # immutable, NEW collection
    trial = invoke(GraphA, apply_delta(winner), version=new_version)  # FULL run
    history.append(trial)

    if trial.score - prev.score < 0.01:
        no_improve_streak += 1
        if no_improve_streak >= 2: stop("no_improvement")
    else:
        no_improve_streak = 0

stop("max_iterations_reached")

finally: build report — REAL metric diffs of baseline vs best version
         {unified_score Δ, faithfulness Δ, latency Δ, total_cost}
         recommendation: accept / keep_iterating / reject
         print full run-history table
```

Key architectural principles inherited from AutoRAG:

| Principle | Meaning |
|---|---|
| **Propose vs verify split** | Improver only proposes candidates and ENDS. Real verification happens when the optimizer re-invokes the graph with a fresh config. |
| **Immutable versions** | Each trial gets `vN+1` and its own Chroma collection. Never mutate a previously-measured version — otherwise comparisons become meaningless. |
| **In-graph chunking** | Chunking happens inside the graph driven by `variant_config` — mirrors production where config changes trigger re-ingestion after observing quality. NOT pre-chunking all variants upfront (that freezes the optimizer's vocabulary at build time). |
| **Honest accounting** | Negative score deltas are recorded, never hidden or retried into better numbers. Judge failures yield `None`, never fabricated 0.0. |
| **Veto above score** | Some failures are not tradeoffs. A great unified score cannot buy back a hallucination. |
| **Bounded loops** | Max 3 in-graph retries; max 3 optimizer iterations; plateau detection (delta < 0.01 twice consecutively). |

---

## 3. Phases

### Phase 0 — Fill pipeline stubs (prerequisite)
The loop can't run without a working pipeline. Implement existing stubs:

| File | To implement |
|---|---|
| `retrieval/search.py` | embed query (EmbeddingClient) → ChromaStore.query(k) → normalize to `[{chunk_id, text, score, metadata}]` |
| `generation/context_assembly.py` | greedy token-budget packing of chunks by score (tiktoken o200k_base, MAX_CONTEXT_TOKENS) |
| `generation/generator.py` | EURI call with SYSTEM_PROMPT + QA_TEMPLATE (already written in prompt_templates.py) |
| `evaluation/ground_truth.py` | fill 6 test queries: `(question, expected_answer, relevant_keywords)` against the Hands-On LLMs book text |
| `main.py::ask()` | thin orchestrator: search → assemble → generate → return dict |

**Retrieval scoring note**: We use keyword-based relevance scoring (not per-version chunk IDs) because chunk IDs change with every config version. Each ground truth query carries keywords; a retrieved chunk is "relevant" if it contains at least one keyword. This is strategy-agnostic and works across all chunking strategies and versions. Sufficient for relative comparison (v1 vs v2 vs v3) in the optimizer loop.

Also: a small normalization shim so all 5 chunkers' outputs become one shape
(`list[dict]`: `{text, heading?, chunk_index}`) — currently they mix
`list[str]` and `list[dict]`.

### Phase 1 — Ingestion agent (LangGraph node)
- Node reads `state["variant_config"]` = `{chunk_strategy, chunk_size, overlap, ...}`
- Runs the selected chunker → embeds → upserts to collection
  `rag_v{N}_{strategy}_{size}` (version isolation à la AutoRAG's
  `pipeline_chunks` partitioned by version string)
- Embedding cache: key = hash(config); if an identical config was embedded
  before, reuse that collection instead of re-embedding (standard prod practice;
  keeps repeat trials cheap without changing structure)
- Writes `chunk_manifest` into state for debugging

### Phase 2 — Evaluator agent (LangGraph node)
Mini-RAGAS: same recipes as RAGAS, hand-rolled (~40 lines each, no ragas lib —
black-box library teaches nothing):

- **faithfulness**: one judge prompt — decompose answer into atomic claims,
  verify each against context, score = supported/total
- **relevance**: one judge prompt — does the answer address the question?
- **retrieval proxy**: mean top-k chunk similarity from search scores
- Judge failure → metric = None (never 0); unified score falls back to
  remaining components

Unified score (mini version of AutoRAG's formula v1.2):

```
unified_score = 0.35·faithfulness + 0.30·relevance + 0.25·retrieval_proxy
                − 0.10·min(latency_ms / 3000, 1)
```

Plus:
- **faithfulness veto**: < 0.5 → `guardrail_blocked=True` (score still returned
  for diagnosis routing)
- **score provenance dict**: {formula_version, weights, raw inputs} stored in
  state — any score re-derivable later (AutoRAG's build_score_provenance idea)

### Phase 3 — Diagnoser agent (LangGraph node)
Pure rule cascade, checked in fixed priority order (first match wins):

| Priority | Trigger | Diagnosis | Confidence |
|---|---|---|---|
| 1 | faithfulness < 0.50 | F-03 Hallucination | 0.97 |
| 2 | no chunks OR all sim < 0.30 | F-01 Retrieval Miss | 0.90 |
| 3 | context tokens > MAX_CONTEXT_TOKENS | F-02 Context Overflow | 0.88 |
| 4 | none fired but score low | F-04 Answer Incomplete | 0.70 (default) |

Each rule carries pre-written `failure_analysis` + `remediation_hint` constants
(deterministic, testable, free — no LLM needed at this scale).

### Phase 4 — Improver agent (LangGraph node)
No runtime intelligence — a formulary lookup:

```python
_VARIANT_PLAYBOOK = {
  "F-01": [ {"k": +3, "chunk_size": -64},
            {"chunk_strategy": "hybrid"},
            {"k": +5, "overlap": +25} ],
  "F-02": [ {"k": -2}, {"chunk_size": -128}, {"k": -2, "chunk_size": -64} ],
  "F-03": [ {"prompt_version": "v2"}, {"chunk_overlap": +32},
            {"prompt_version": "v2", "k": +2} ],
  "F-04": [ {"chunk_size": +128}, {"k": +2, "chunk_size": +64},
            {"chunk_size": +256, "overlap": +50} ],
}
_SCORE_DELTA_ESTIMATES = {...}   # labeled ESTIMATES, never presented as measured
```

- `_apply_delta(base_config, delta)`: numbers ADD, strings REPLACE
- Generate 3 candidates → pick highest estimated score as winner
- Store ALL candidates in state as `improver_candidates`
  (winner flagged `is_winner=True`) — auditability of decisions
- Node then ENDS the graph (propose-only; verification is the optimizer's job)

### Phase 5 — Optimizer loop
As specified in §2 diagram. New files:
- `agents/optimizer.py::run_optimization_loop(pipeline, target=0.85, max_iterations=3)`
- Reads winning candidate from the previous run's final state
- Per trial: builds fresh `initial_state` with `variant_config=candidate`,
  `version=f"v{N}"` → invokes Graph A end-to-end (full re-chunk/re-embed)
- Stop conditions in AutoRAG's order: blocked_faithfulness / target_reached /
  hitl_required / no_candidates / no_improvement (×2, delta<0.01) /
  max_iterations_reached
- Final report: baseline vs best over REAL metrics + recommendation +
  printed run-history table

### Phase 6 (OPTIONAL) — Quality drift detection (F-06)
Drift-over-time needs run history, which this project lacks naturally, so:
- Append `{version, unified_score, timestamp}` to `runs_history.jsonl` every run
- Before diagnosing: check observer-style rule — ≥2 of last 5 runs declining
  AND cumulative drop ≥ 0.05 → F-06 Quality Drift
- Testable by simulating a degrading sequence in the history file
- ~30 lines; teaches trend-vs-acute detection pattern

---

## 4. Cross-cutting rules

| Rule | Detail |
|---|---|
| LLM retry/fallback | Wrapper: 2 attempts, exponential backoff on rate limit; on final failure return None — caller treats as missing metric, never 0 |
| Judge model | Same EURI gpt-4o-mini as generation in v1; `JUDGE_MODEL` constant in settings for future decoupling (self-grading bias caveat documented) |
| Cost tracking | tiktoken token counts × price constants (gpt-4o-mini) accumulated per LLM call into `state["cost_usd"]`; optimizer report shows total loop spend |
| Latency tracking | `time.perf_counter()` spans per stage → `state["stage_latencies_ms"]`; feeds the unified-score latency penalty |
| State | Single TypedDict `RunState` (mirrors GraphState): query, config, version, chunks, answer, metrics, failure_type, improver_candidates, retry_count, trace |
| Determinism | All thresholds/confidences/playbooks are module-level constants with comments citing their AutoRAG origin |

---

## 5. Thresholds table

| Constant | Value | Purpose |
|---|---|---|
| `UNIFIED_TARGET` | 0.85 | autonomous accept band |
| `HITL_LOW` | 0.70 | gray band lower bound (interrupt) |
| `FAITHFULNESS_FLOOR` | 0.50 | hard veto |
| `RETRIEVAL_SIM_FLOOR` | 0.30 | F-01 trigger |
| `LATENCY_CAP_MS` | 3000 | latency penalty saturation |
| `MAX_RETRIES` | 3 | in-graph diagnose/improve cap |
| `MAX_ITERATIONS` | 3 | optimizer trial cap |
| `NO_IMPROVEMENT_DELTA` | 0.01 | plateau threshold |

---

## 6. File plan (new code)

```
project_rag/
├── agents/
│   ├── __init__.py
│   ├── state.py          # RunState TypedDict + initial_state()
│   ├── graph.py          # build_pipeline_graph() — nodes + conditional edges
│   ├── evaluator.py      # mini-RAGAS judges + unified score + veto
│   ├── diagnoser.py      # rule cascade F-01..F-04 (+F-06 in Phase 6)
│   ├── improver.py       # _VARIANT_PLAYBOOK + _apply_delta
│   ├── optimizer.py      # run_optimization_loop() + report builder
│   └── llm_utils.py      # retry wrapper, cost accounting, latency span helper
├── retrieval/search.py            # filled (Phase 0)
├── generation/context_assembly.py # filled (Phase 0)
├── generation/generator.py        # filled (Phase 0)
└── PLAN_SELF_IMPROVING.md         # this file
```

---

## 7. Suggested build & test order

1. Phase 0 → verify: `python main.py "How do embeddings represent meaning?"`
   returns a grounded answer
2. Phase 2 standalone first (evaluator is testable without the graph):
   score a known-good answer vs a deliberately wrong one — veto should fire
3. Phases 1+3+4 wired into graph → single failing run produces
   `failure_type` + 3 candidates in final state
4. Phase 5 → watch a full optimization session: baseline v1 scored low →
   trials v2/v3 → stop condition hit → report table
5. Phase 6 optional

Manual kill-switches while learning: temporarily set `_VARIANT_PLAYBOOK[F-code]`
to a delta you KNOW helps/hurts, confirm the loop converges/diverges honestly.

---

## 8. Learning Map — mini component ↔ AutoRAG origin

| This project | AutoRAG equivalent |
|---|---|
| `agents/state.py` RunState | `app/core/state.py` GraphState + initial_state() |
| `agents/graph.py` conditional edges | `app/core/workflow.py:242` build_autorag_graph(); router priority ordering |
| ingestion node + versioned collections | `app/graph/nodes/ingestion.py`; migration 0016 pipeline_chunks partitioned by version string |
| evaluator claim-verification faithfulness | `app/services/ragas_service.py` compute_ragas() recipes |
| judge-context = exact generation context | `evaluator.py:96` build_ragas_context_texts() (P0 fix — judge must see what generator saw) |
| unified score formula + weights | `app/services/evaluation_service.py` compute_unified_score() (formula v1.2); slo.yaml thresholds |
| faithfulness veto | `evaluator.py:569` hard_block branch (guardrail_blocked, reason="hallucination") |
| score provenance dict | `evaluator.py:540` build_score_provenance() |
| diagnoser rule cascade | `app/graph/nodes/diagnoser.py:166` _rule_based_classify() (thresholds L41-44) |
| improver playbook | `app/graph/nodes/improver.py:58` _VARIANT_PLAYBOOK, :88 _SCORE_DELTA_ESTIMATES |
| propose-only improver ending graph | AutoRAG Phase E1 finding (31-Jul-2026): removed in-graph improver→ingestion edge — silent re-embed corruption |
| HITL interrupt | `workflow.py` _hitl_approval_node() using LangGraph interrupt(); POST /approve resumes |
| optimizer loop + stop conditions | `app/services/optimizer_service.py:404-514` run_optimization_loop(); stop order at :473-499 |
| winner read-back from persisted run | `optimizer_service.py:105-127` prepare_apply_improvement() (VariantNotFoundError — never fabricate) |
| honest negative deltas | `optimizer_service.py:562-565` docstring: regression persisted, not hidden |
| plateau detection | `optimizer_service.py:493-499` consecutive_no_improvement >= 3 |
| judge model decoupling note | ADR-012 (separate RAGAS judge chain) |
| drift rule | `observer.py` quality_drift flag; `diagnoser.py:247` F-06 branch |

---

## 9. Out-of-scope reminders (do NOT creep)

If tempted to add: deploy/canary, MLflow, Prometheus, PII, injection guards,
cost-limit enforcement, Postgres, batch eval, notification flows — stop.
They are real production concerns but orthogonal to understanding
evaluate→diagnose→improve→optimize. Revisit only after the loop is mastered.
