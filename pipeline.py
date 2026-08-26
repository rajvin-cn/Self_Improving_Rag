"""Pipeline orchestrator — chains retrieval → assembly → generation → LLM-judge evaluation.

Mirrors AutoRAG's evaluation flow:
  1. Retrieval metrics (keyword-based, NO LLM call) — computed FIRST
  2. Answer generation (from compressed context)
  3. LLM-judge metrics: faithfulness, relevance, correctness
  4. Retrieval score: 0.5 × ContextPrecision + 0.5 × ContextRecall
  5. Unified score: exact AutoRAG formula v1.2
     0.25×Recall + 0.35×Quality + 0.25×Faithfulness − latency_pen − cost_pen

Design note: We NEVER skip evaluation based on retrieval quality.
AutoRAG computes all metrics regardless, because the diagnoser needs the full
picture to classify failures. A bad retrieval run still produces an answer
(even if it's "I don't know"), and that answer must be scored to prove
how bad the run was. The unified score naturally penalizes bad retrieval
through the Recall term (0.25×recall).
"""

import json
import time
from openai import OpenAI
from config import (
    DEFAULT_CONFIG, EURI_API_KEY, EURI_BASE_URL, LLM_MODEL, JUDGE_MODEL,
    PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M,
)
from state import RunState, initial_state
from retrieval import search
from generation import assemble_context, generate
from ground_truth import TEST_QUERIES

# ─── LLM Judge Prompts (mirrors AutoRAG's RAGAS recipes) ─────────────────────

_FAITHFULNESS_PROMPT = """You are an evaluation judge. Analyze whether the ANSWER is faithful to the CONTEXT.

Step 1: Break the ANSWER into individual atomic claims (one fact per claim).
Step 2: For EACH claim, determine if it is verifiable from the CONTEXT.
Step 3: Return faithfulness = supported_claims / total_claims.

Respond ONLY with valid JSON:
{{"claims": ["claim 1", "claim 2", ...], "supported": [true, false, ...], "faithfulness": 0.85}}

CONTEXT:
{context}

ANSWER:
{answer}
"""

_RELEVANCE_PROMPT = """You are an evaluation judge. Does the ANSWER address the QUESTION?

Score 1.0 if the answer directly addresses the question.
Score 0.0 if the answer is about a different topic.
Score in between for partial relevance.

Respond ONLY with valid JSON:
{{"score": 0.85, "reasoning": "one brief sentence"}}

QUESTION:
{question}

ANSWER:
{answer}
"""

_CORRECTNESS_PROMPT = """You are an evaluation judge. Compare the ANSWER to the EXPECTED_ANSWER.

Score 1.0 if the answer conveys the same information as the expected answer.
Score 0.0 if the answer contradicts or misses the key facts.
Score in between for partial correctness.

Respond ONLY with valid JSON:
{{"score": 0.85, "reasoning": "one brief sentence"}}

QUESTION:
{question}

EXPECTED_ANSWER:
{expected_answer}

ANSWER:
{answer}
"""


def _llm_judge(prompt: str) -> dict:
    """Call the judge LLM and parse JSON response. Returns empty dict on failure."""
    client = OpenAI(api_key=EURI_API_KEY, base_url=EURI_BASE_URL)
    try:
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=512,
        )
        raw = resp.choices[0].message.content or "{}"
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
    except Exception:
        return {}


def _judge_faithfulness(answer: str, context: str) -> float:
    """LLM-judge: break answer into claims, verify each against context."""
    prompt = _FAITHFULNESS_PROMPT.format(context=context, answer=answer)
    result = _llm_judge(prompt)
    score = result.get("faithfulness")
    if score is not None:
        return float(score)
    refusal = any(p in answer.lower() for p in ["i don't have enough", "i cannot find"])
    return 0.3 if refusal else 0.7


def _judge_relevance(answer: str, query: str) -> float:
    """LLM-judge: does the answer address the question?"""
    prompt = _RELEVANCE_PROMPT.format(question=query, answer=answer)
    result = _llm_judge(prompt)
    score = result.get("score")
    return float(score) if score is not None else 0.5


def _judge_correctness(answer: str, query: str, expected_answer: str) -> float | None:
    """LLM-judge: compare answer to ground truth. Returns None if no ground truth."""
    prompt = _CORRECTNESS_PROMPT.format(
        question=query, expected_answer=expected_answer, answer=answer
    )
    result = _llm_judge(prompt)
    score = result.get("score")
    return float(score) if score is not None else None


# ─── Retrieval Metrics (keyword-based, NO LLM call) ──────────────────────────

def _find_keywords(query: str) -> list[str] | None:
    """Find ground truth keywords for a query. Returns None if not found."""
    for q, _, kws in TEST_QUERIES:
        if q.lower() == query.lower():
            return kws
    return None


def precision_at_k(chunks: list[dict], keywords: list[str], k: int = 5) -> float:
    """Fraction of top-k retrieved chunks that contain at least one keyword.

    Precision@k = relevant chunks in top-k / k
    A chunk is "relevant" if its text contains at least one ground truth keyword.
    """
    if not chunks or not keywords:
        return 0.0
    top_k = chunks[:k]
    relevant = sum(
        1 for c in top_k
        if any(kw.lower() in c.get("text", "").lower() for kw in keywords)
    )
    return relevant / len(top_k)


def recall_at_k(chunks: list[dict], keywords: list[str], k: int = 5) -> float:
    """Fraction of keywords found in the top-k retrieved chunks.

    Recall@k = unique keywords found in top-k / total keywords
    Approximates "did we find all the relevant stuff?" without ground truth IDs.
    """
    if not chunks or not keywords:
        return 0.0
    top_k = chunks[:k]
    found_keywords = set()
    for c in top_k:
        text = c.get("text", "").lower()
        for kw in keywords:
            if kw.lower() in text:
                found_keywords.add(kw.lower())
    return len(found_keywords) / len(keywords)


def _compute_retrieval_score(
    chunks: list[dict],
    keywords: list[str] | None,
    k: int = 5,
) -> float:
    """Retrieval sub-score: 0.5 × ContextPrecision + 0.5 × ContextRecall.

    Mirrors AutoRAG's compute_retrieval_score exactly.
    When keywords exist (ground truth query): uses precision@k + recall@k.
    When no keywords (ad-hoc query): falls back to avg chunk similarity.
    """
    if not chunks:
        return 0.0

    if keywords:
        precision = precision_at_k(chunks, keywords, k=k)
        recall = recall_at_k(chunks, keywords, k=k)
        return 0.5 * precision + 0.5 * recall

    # Fallback: avg similarity (no ground truth keywords available)
    return sum(c.get("score", 0) for c in chunks) / len(chunks)


def _compute_quality_score(
    answer_relevancy: float,
    answer_correctness: float | None,
) -> float:
    """Quality sub-score: mirrors AutoRAG's compute_quality_score.

    Quality = 0.6 × AnswerCorrectness + 0.4 × AnswerRelevancy
    Falls back to AnswerRelevancy alone if no ground truth.
    """
    if answer_correctness is not None:
        return 0.6 * answer_correctness + 0.4 * answer_relevancy
    return answer_relevancy


def _compute_unified_score(
    recall: float,
    quality: float,
    faithfulness: float,
    latency_ms: int,
    cost_usd: float,
) -> float:
    """AutoRAG's exact unified score formula v1.2.

    Score = 0.25×Recall + 0.35×Quality + 0.25×Faithfulness
            − 0.10×min(latency/3000, 1)
            − 0.05×min(cost/MAX_QUERY_COST, 1)

    MAX_QUERY_COST = $0.01 (generous cap for this project)
    """
    MAX_QUERY_COST = 0.01
    latency_penalty = 0.10 * min(latency_ms / 3000.0, 1.0)
    cost_penalty = 0.05 * min(cost_usd / MAX_QUERY_COST, 1.0)

    score = (
        0.25 * recall
        + 0.35 * quality
        + 0.25 * faithfulness
        - latency_penalty
        - cost_penalty
    )
    return round(max(0.0, min(1.0, score)), 4)


def run_pipeline(
    query: str,
    config: dict | None = None,
    version: str = "v1",
) -> RunState:
    """Run the full RAG pipeline with LLM-judge evaluation.

    Flow: retrieval → retrieval metrics → context assembly → generation → LLM-judge scoring

    Args:
        query: The user's question.
        config: Pipeline config dict. Defaults to DEFAULT_CONFIG.
        version: Version string for collection naming ("v1", "v2", ...).

    Returns:
        RunState with answer, LLM-judge scores, retrieval metrics, costs, and metadata.
    """
    start = time.perf_counter()
    cfg = config or DEFAULT_CONFIG
    state = initial_state(query=query, config=cfg, version=version)

    # Build collection name from version + strategy + chunk_size
    strategy = cfg.get("chunk_strategy", "fixed_size")
    chunk_size = cfg.get("chunk_size", 256)
    collection_name = f"rag_{version}_{strategy}_{chunk_size}"
    state["collection_name"] = collection_name

    # ── Step 1: Retrieval ─────────────────────────────────────────────────
    k = cfg.get("retrieval_k", 5)
    chunks = search(collection_name, query, k=k)
    state["retrieved_chunks"] = chunks
    state["chunk_count"] = len(chunks)

    # ── Step 2: Retrieval Metrics (keyword-based, NO LLM call) ────────────
    # Computed FIRST — cheap, no LLM. But we NEVER skip evaluation based on
    # these results. AutoRAG computes all metrics regardless because the
    # diagnoser needs the full picture to classify failures.
    keywords = _find_keywords(query)
    precision = precision_at_k(chunks, keywords, k=k) if keywords else 0.0
    recall_kw = recall_at_k(chunks, keywords, k=k) if keywords else 0.0
    retrieval_score = _compute_retrieval_score(chunks, keywords, k=k)

    state["retrieval_score"] = retrieval_score
    state["retrieval_precision"] = precision
    state["retrieval_recall"] = recall_kw

    # ── Step 3: Context Assembly ──────────────────────────────────────────
    max_tokens = cfg.get("max_context_tokens", 4000)
    context, context_tokens = assemble_context(chunks, max_tokens=max_tokens)
    state["context"] = context
    state["context_tokens"] = context_tokens

    # ── Step 4: Generation ────────────────────────────────────────────────
    prompt_version = cfg.get("prompt_template", "v1")
    gen_result = generate(context, query, prompt_version=prompt_version)
    state["answer"] = gen_result["answer"]
    state["generation_cost_usd"] = gen_result["cost_usd"]
    state["generation_latency_ms"] = gen_result["latency_ms"]

    # ── Step 5: LLM-Judge Evaluation (mirrors AutoRAG's evaluator_node) ───
    # Always computed, even when retrieval is garbage. The diagnoser needs
    # all metrics to distinguish F-01 (bad retrieval) from F-03 (hallucination).
    answer = gen_result["answer"]

    faithfulness = _judge_faithfulness(answer, context)
    relevance = _judge_relevance(answer, query)

    expected_answer = None
    for q, ea, _ in TEST_QUERIES:
        if q.lower() == query.lower():
            expected_answer = ea
            break
    correctness = _judge_correctness(answer, query, expected_answer) if expected_answer else None

    # ── Step 6: Compute sub-scores (AutoRAG's exact recipe) ───────────────
    quality = _compute_quality_score(relevance, correctness)

    # ── Step 7: Unified Score (AutoRAG formula v1.2) ──────────────────────
    latency_ms = int((time.perf_counter() - start) * 1000)
    cost_usd = gen_result["cost_usd"]

    unified_score = _compute_unified_score(
        recall=retrieval_score,
        quality=quality,
        faithfulness=faithfulness,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
    )

    state["unified_score"] = unified_score
    state["faithfulness"] = faithfulness
    state["relevance"] = relevance
    state["correctness"] = correctness
    state["cost_usd"] = cost_usd
    state["latency_ms"] = latency_ms

    return state
