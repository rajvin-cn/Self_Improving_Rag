#!/usr/bin/env python3
"""Self-Improving RAG — Query the pipeline and see scored results.

Usage:
  python main.py                                    # default query
  python main.py "What is tokenization?"            # custom query
"""

import sys
from config import DEFAULT_CONFIG
from pipeline import run_pipeline

DEFAULT_QUERY = "How do embeddings represent meaning?"


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUERY
    config = DEFAULT_CONFIG

    strategy = config.get("chunk_strategy", "fixed_size")
    chunk_size = config.get("chunk_size", 256)
    k = config.get("retrieval_k", 5)
    version = "v1"
    collection_name = f"rag_{version}_{strategy}_{chunk_size}"

    print("=" * 50)
    print("  Self-Improving RAG")
    print("=" * 50)
    print(f"  Query:   {query}")
    print(f"  Config:  strategy={strategy}, chunk_size={chunk_size}, k={k}")
    print(f"  Version: {version}")
    print()

    # Auto-ingest if collection doesn't exist
    try:
        from vector_store import ChromaStore
        store = ChromaStore(collection_name)
        if store.count() == 0:
            print(f"  Collection '{collection_name}' not found — ingesting first...")
            print()
            from ingest import ingest
            ingest(strategy=strategy, chunk_size=chunk_size, version=version)
            print()
    except Exception:
        print(f"  Collection '{collection_name}' not found — ingesting first...")
        print()
        from ingest import ingest
        ingest(strategy=strategy, chunk_size=chunk_size, version=version)
        print()

    # Run pipeline
    print("  Running pipeline...")
    print()
    state = run_pipeline(query, config, version=version)

    # Print results
    print("-" * 50)
    print("  RESULTS")
    print("-" * 50)
    print(f"  Answer: {state['answer'][:300]}...")
    print()
    print(f"  Faithfulness:    {state['faithfulness']:.2f}")
    print(f"  Relevance:       {state['relevance']:.2f}")
    if state.get("correctness") is not None:
        print(f"  Correctness:     {state['correctness']:.2f}")
    else:
        print(f"  Correctness:     N/A (no ground truth)")
    print(f"  Retrieval:       {state['retrieval_score']:.2f}")
    print(f"  Unified Score:   {state['unified_score']:.2f}")
    print()
    print(f"  Cost:            ${state['cost_usd']:.4f}")
    print(f"  Latency:         {state['latency_ms']}ms")
    print(f"  Chunks:          {state['chunk_count']}")
    print(f"  Context tokens:  {state['context_tokens']}")
    print("-" * 50)


if __name__ == "__main__":
    main()
