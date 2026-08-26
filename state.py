"""RunState — typed dict that carries data through the pipeline.

Mirrors AutoRAG's GraphState (app/core/state.py) but simplified for learning.
Every node reads and writes fields from this shared state.
"""

from typing import TypedDict, Any


class RunState(TypedDict, total=False):
    """Fields that flow through the pipeline.

    total=False means all fields are optional — nodes only write what they own.
    """
    # Input
    query: str
    config: dict[str, Any]          # {chunk_strategy, chunk_size, k, ...}
    version: str                    # "v1", "v2", ...

    # Ingestion
    collection_name: str
    chunk_count: int

    # Retrieval
    retrieved_chunks: list[dict]    # [{chunk_id, text, score, metadata}, ...]
    retrieval_score: float          # 0.5 × precision + 0.5 × recall
    retrieval_precision: float      # precision@k (keyword-based)
    retrieval_recall: float         # recall@k (keyword-based)

    # Context assembly
    context: str
    context_tokens: int

    # Generation
    answer: str
    generation_cost_usd: float
    generation_latency_ms: int

    # Evaluation
    unified_score: float
    faithfulness: float
    relevance: float
    correctness: float | None          # None if no ground truth
    retrieval_score: float
    cost_usd: float
    latency_ms: int

    # Diagnosis (filled by diagnoser node)
    failure_type: str               # "F-01", "F-02", "F-03", "F-04"
    confidence: float
    remediation_hint: str

    # Improvement (filled by improver node)
    improver_candidates: list[dict] # [{variant_id, config, estimated_score, is_winner}, ...]

    # Loop control
    retry_count: int
    improvement_attempt: int


def initial_state(
    query: str,
    config: dict[str, Any],
    version: str = "v1",
) -> RunState:
    """Create a fresh RunState with defaults."""
    return RunState(
        query=query,
        config=config,
        version=version,
        retry_count=0,
        improvement_attempt=0,
    )
