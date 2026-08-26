# Project RAG — Progress

## Phase 0: Architecture & Planning ✅
- [x] Project scaffold created (all folders, skeleton files)
- [x] `.venv` + requirements installed (openai, chromadb, numpy, tiktoken, ipykernel)
- [x] `.env` configured for EURI API
- [x] `explore.ipynb` created for hands-on experiments
- [x] `project_rag_learning.md` created (sprint contract)

## Phase 1: Document Loading ✅
- [x] `ingestion/loader.py` — reads `.txt` files, normalizes text, returns structured records
- [x] Tokenizer: `o200k_base` (matching gpt-4o-mini)
- [x] Verified on both books (Hands-On LLMs: 148,793 tokens)

### Key Decisions
- Metadata per record: `source`, `char_offset`, `heading`
- Chunking strategy NOT stored in metadata — encoded by collection name
- Tokenizer must match the generation LLM (not the embedding model)

## Phase 2: Chunking Strategies ✅

### Strategy 1: Fixed-Size Token Chunking ✅
- [x] `ingestion/chunking/fixed_size.py` implemented
- [x] Takes text, chunk_size (tokens), overlap (tokens)
- [x] Verified: 101-token sentence → 10 chunks of 10 tokens

### Strategy 2: Recursive Character Split ✅
- [x] `ingestion/chunking/recursive_split.py` implemented
- [x] Splits by `\n\n` → `\n` → `. ` → ` ` then merges to chunk_size
- [x] Supports character-based overlap

### Strategy 3: Semantic (Embedding-Based) ✅
- [x] `ingestion/chunking/semantic_chunk.py` implemented
- [x] Sliding window comparison with configurable threshold
- [x] Dependency injection for embed function (works with EURI)
- [x] Threshold controls granularity: 0.3 (coarse) → 0.5 (fine)

### Strategy 4: Structure-Aware (Heading + Page) ✅
- [x] `ingestion/chunking/structure_chunk.py` implemented
- [x] Splits on page markers, flushes on chapter heading change
- [x] Each chunk carries heading, page_start, page_end metadata

### Strategy 5: Hybrid (Structure + Token Sliding) ✅
- [x] `ingestion/chunking/hybrid_chunk.py` implemented
- [x] `extract_sections()` shared with structure chunker
- [x] Each section split into fixed-size token chunks with heading metadata

### Comparison Runner ✅
- [x] `ingestion/chunking/compare.py` — runs all 5 strategies side by side
- [x] Prints: chunk count, avg size, metadata presence, overlap usage
- [x] Configurable semantic threshold for noisy vs clean text

## Key Decisions
- Metadata per chunk: heading, chunk_index (hybrid also has page_start/end)
- Tokenizer (o200k_base) matches generation LLM, not embedding model
- Semantic chunking uses injectable embed_fn — decoupled from embedding source
- Structure boundaries at chapter level only (not sub-sections)

## Phase 3: Embeddings ✅
- [x] EURI embedding client (`ingestion/embeddings.py`) implemented
- [x] Supports batch embedding via OpenAI-compatible API
- [x] Verified: 256-dim vectors, working with text-embedding-3-small
- [x] Used by semantic chunker via dependency injection

## Phase 4: Vector Store (Not started)
- [ ] ChromaDB collection creation + upsert
- [ ] Ingestion pipeline orchestration

## Phase 5-10: Retrieval → Generation → Eval → Production (Not started)

---

## Future: Cohere & Supabase (When Moving to New Env)

| Component | What changes | When |
|-----------|-------------|------|
| **Cohere Rerank** | Optional reranker — `retrieval/cohere_reranker.py` gated by `COHERE_API_KEY` | New env |
| **Cohere Embed** | Optional EURI comparison — compare embedding quality on sample queries | New env |
| **Supabase pgvector** | Production vector store — `vector_store/supabase_store.py` with same interface as ChromaDB | New env |
| **sentence-transformers** | Local embeddings (no API cost) — requires torch | New env |
| **requirements add** | `cohere`, `supabase`, `sentence-transformers`, `torch` | New env |

## Next Immediate Step
**Understand overlap in fixed-size chunking.** Run the overlap=2 example and compare output with overlap=0. Then we'll build strategies 2-5 and the comparison runner.
