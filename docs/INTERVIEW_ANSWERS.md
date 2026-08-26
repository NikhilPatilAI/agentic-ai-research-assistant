# Agentic AI Research Assistant — Interview Answer Bank

These answers are grounded in the current repository, its persisted artifacts, and a fresh local test run on 2026-08-25 (`52 passed, 1 skipped`). Where a question assumes a feature that the current code does not implement, the answer says so directly.

## Project, architecture, and agents

**1. Explain your Agentic AI Research Assistant project.**  
It is a multi-agent retrieval-augmented research system built with FastAPI and LangGraph. For each question it can collect current web evidence through Tavily and local evidence through ChromaDB or FAISS, check whether the evidence is sufficient, synthesize a cited answer with an LLM, cache reusable responses in Redis, and expose both REST and genuinely streamed WebSocket interfaces.

**2. What problem does the system solve?**  
It reduces the time and inconsistency involved in researching across live web sources and a private document collection. Instead of asking an LLM to answer from memory, it retrieves evidence, keeps source metadata, checks grounding, and produces an answer with citations and confidence information.

**3. What is the complete architecture?**  
The client calls FastAPI by REST or WebSocket. The API performs deterministic prompt-injection checks, a Redis semantic-cache lookup, and NeMo input-guardrail checking. LangGraph then runs web research and local retrieval concurrently; local retrieval itself runs vector and keyword retrieval concurrently and optionally applies Cohere reranking. A fact-check node evaluates source sufficiency, a synthesis node produces the answer, and the API redacts email/phone PII, records metrics/session data, caches the response, and returns it. Supporting components include Groq/OpenRouter/OrcaRouter/OpenCode model adapters, Sentence Transformers embeddings, Chroma/FAISS persistence, LangSmith-compatible tracing configuration, MLflow experiment logging, Docker Compose, and Kubernetes manifests.

**4. Walk me through one user query end to end.**  
The API validates and normalizes the query, checks injection patterns, builds a cache fingerprint, and tries Redis. On a miss it applies input guardrails and creates the initial LangGraph state. The `parallel_evidence` node runs Tavily research and local retrieval together; local retrieval combines vector and keyword candidates and optionally reranks them. The fact-check node records grounding and sources, synthesis generates the structured answer, and the API builds citations/evidence, redacts PII, saves the session and metrics, writes the cache entry, and returns the result. In WebSocket mode, provider token deltas are emitted before the final completion event.

**5. Why did you choose this architecture?**  
The responsibilities have different latency and failure characteristics. A state graph makes data flow and termination explicit; parallel evidence collection reduces avoidable latency; interchangeable vector/model adapters make comparisons possible; and optional services such as Redis, Cohere, MLflow, and LangSmith can degrade without taking down the core answer path.

**6. What are the four agents in your system?**  
Research, Retrieval, Fact-check, and Synthesis.

**7. What responsibility does each agent have?**  
Research plans up to two web queries and normalizes Tavily results. Retrieval obtains local vector and keyword candidates and optionally reranks them. Fact-check evaluates whether enough evidence exists and records grounding sources/confidence. Synthesis turns the evidence into the final answer, citations, key facts, and follow-up questions.

**8. How do the agents communicate?**  
They do not call each other directly. They read and return a shared `AgentState` dictionary, and LangGraph passes that state between nodes. The parallel evidence wrapper gives each branch an isolated shallow copy and explicitly merges their results, timings, errors, and warnings.

**9. What information is stored in the LangGraph state?**  
It stores the query, query type, answer style, subquestions, web results, retrieved chunks, evidence, grounding flag and sources, final answer, citations, confidence, key facts, follow-ups, messages, warnings, agent timings/status/errors, source quality, cache flag, token/latency values, retrieval-attempt count, and per-request web/vector enable flags. `timings` is also populated at runtime, although it is not currently declared in the `TypedDict`.

**10. How does control move between agents?**  
The compiled graph is `parallel_evidence -> factcheck -> synthesis -> END`. Inside `parallel_evidence`, research and retrieval run concurrently and join before fact-checking.

**11. Which parts execute sequentially?**  
Input/cache/guardrail work precedes the graph. After the evidence join, fact-check runs, then synthesis, then response formatting, PII redaction, persistence, metrics, and caching.

**12. Which parts execute in parallel?**  
Web research and local retrieval run concurrently with `asyncio.gather`. The Research Agent can execute two Tavily queries concurrently, and the Retrieval Agent executes vector and keyword search concurrently.

**13. How do you prevent infinite agent loops?**  
The production graph is a fixed acyclic graph with one terminal `END` edge. There is no edge back to retrieval, so one invocation cannot loop.

**14. What happens if retrieval does not find enough evidence?**  
Fact-check marks the state ungrounded or low-confidence, but synthesis still executes and must work only from available evidence. If there are no sources or no usable model output, the system returns a transparent fallback. The current graph does not automatically retry retrieval.

**15. What was the most difficult engineering problem?**  
A strong answer is: making the 50K retrieval claim reproducible and defensible across two stores. That required a real corpus, deterministic chunk IDs, global deduplication, resumable batched embeddings, aligned vector/metadata persistence, a hard evidence gate, and correcting the saved 95.5% metric from “Recall@10” to the more accurate article-label Hit Rate@10.

## LangGraph implementation

**16. How exactly did you implement the LangGraph state machine?**  
`core/graph.py` creates `StateGraph(AgentState)`, registers `parallel_evidence`, `factcheck`, and `synthesis`, sets `parallel_evidence` as the entry point, adds fixed edges through synthesis to `END`, and compiles it. `run_pipeline` calls `graph.ainvoke(initial_state(...))`; `stream_pipeline` runs the same logical stages but directly streams synthesis deltas.

**17. What nodes exist in your graph?**  
Three compiled nodes: `parallel_evidence`, `factcheck`, and `synthesis`. Research and Retrieval are functions run inside `parallel_evidence`, not separate compiled graph nodes in the current version.

**18. What conditional edges exist?**  
None in the current production graph. All graph edges are unconditional.

**19. What fields exist in your graph state?**  
The declared fields are `query`, `web_results`, `retrieved_chunks`, `is_grounded`, `grounding_sources`, `final_answer`, `citations`, `confidence_score`, `key_facts`, `follow_up_questions`, `subquestions`, `evidence`, `warnings`, `agent_timings`, `agent_statuses`, `agent_errors`, `messages`, `query_type`, `answer_style`, `source_quality`, `cache_hit`, `total_tokens_used`, `latency_ms`, `retrieval_attempts`, `include_web_search`, and `include_vector_search`. The runtime also uses `timings`.

**20. How are retrieval attempts tracked?**  
`initial_state` sets `retrieval_attempts` to zero. The Retrieval Agent increments it on entry, and `gather_evidence` merges the resulting value. In the current no-loop graph, a normal request records one attempt.

**21. How is termination implemented?**  
The synthesis node has a direct edge to LangGraph's `END`. API-level `asyncio.wait_for` also bounds the full request, with a default 120-second pipeline timeout.

**22. How are exceptions handled inside graph nodes?**  
Each parallel evidence branch catches exceptions and returns the original state plus error status; the join adds `agent_errors` and warnings. `timed_node` catches fact-check/synthesis exceptions, records status/timing, and gives synthesis a safe fallback answer. Agents also contain provider-specific fallbacks.

**23. How do parallel web and document retrieval join together?**  
`asyncio.gather` waits for the measured Research and Retrieval tasks. The wrapper copies web results/source quality from Research and chunks/attempt count from Retrieval, merges warnings and timings, and records branch status/errors before sending one combined state to fact-check.

**24. How do you test graph routing?**  
The suite injects fake async research and retrieval functions, verifies they overlap in time, checks both outputs are present after the join, and validates the emitted stream-event order. Because the current graph has no conditional edges, there are no branch-route truth-table tests.

**25. What happens if one graph node fails?**  
An evidence branch failure degrades only that source path; the other branch can still feed fact-check and synthesis. Fact-check provider failure falls back to deterministic source-presence logic. Synthesis failure returns a transparent fallback. A request-level timeout becomes HTTP 504 or a WebSocket `pipeline_timeout` event.

## Models, providers, Groq, and Tavily

**26. Which model is actually used?**  
The default application configuration uses Groq `llama-3.3-70b-versatile` for research planning, fact-checking, and synthesis. The provider abstraction also supports OpenRouter, OrcaRouter, and the OpenCode CLI. The valid 20-case local RAGAS artifact used `opencode/nemotron-3.5-lightning-free`, so do not describe that evaluation as a Groq/LLaMA run.

**27. How is LLaMA 3.3 70B configured?**  
It is the default in `GROQ_MODEL`, `PRIMARY_MODEL`, `RESEARCH_MODEL`, `FACT_CHECK_MODEL`, and `SYNTHESIS_MODEL`. Defaults are temperature 0.1, 60-second provider timeout, 2,048 maximum tokens, and two provider retries; fact-check overrides temperature to zero and synthesis uses 0.1.

**28. How is Groq integrated?**  
`GroqModelProvider` wraps LangChain's `ChatGroq` and exposes synchronous `invoke`, async `ainvoke`, async `astream`, model discovery, metadata, and health checking. A role-based registry constructs separate provider instances from environment configuration.

**29. Which agents call the LLM?**  
Research can call it to generate search queries, Fact-check calls it to evaluate evidence sufficiency, and Synthesis calls it to produce the answer. Retrieval itself does not call the generative LLM; embeddings and optional Cohere reranking are separate model operations.

**30. How many possible LLM calls can one request generate?**  
On a cache miss with web enabled and model credentials available, the normal graph makes at most three generative calls: one research-planning call, one fact-check call, and one synthesis call. Provider-level retries may create additional HTTP attempts, but they are retries of those logical calls. A cache hit makes zero pipeline LLM calls.

**31. How does your model provider abstraction work?**  
`ModelProviderRegistry.from_env` selects Groq, OpenRouter, OrcaRouter, or OpenCode, constructs a provider per role, and exposes them through `get_model_provider(role)`. All providers share `invoke`, `ainvoke`, `astream`, model metadata, and health/discovery-style behavior where supported.

**32. Which model parameters are configurable?**  
Provider, primary and per-role model IDs, global/per-role temperatures, timeout, max tokens, max retries, and provider-specific endpoints/credentials are configurable. OpenCode also supports executable/server configuration and bounded server retries.

**33. How are model timeouts handled?**  
The provider receives `MODEL_TIMEOUT_SECONDS` (60 by default), and the whole pipeline has a separate 120-second API timeout. WebSocket iteration uses the remaining request deadline for each next event.

**34. How are provider retries handled?**  
Groq/OpenAI-compatible LangChain clients receive `max_retries=2` by default. OpenCode server calls use bounded retries with short exponential waits capped at four seconds. The strict evaluation harness has its own explicit bounded pipeline/RAGAS retries and wait caps.

**35. What happens if Groq becomes unavailable?**  
There is no automatic cross-provider failover in the normal application. Research falls back to the original user query for Tavily, fact-check uses deterministic source-presence logic, and synthesis returns a transparent fallback rather than inventing an answer.

**36. How does provider health checking work?**  
`GroqModelProvider.health_check` calls the Groq models endpoint and reports `ready`, `invalid_model`, or `unreachable`. API health endpoints also report configuration/reachability for model, vector store, Redis, Tavily, Cohere, MLflow, and LangSmith, with explicit criticality. One limitation is that `/health/ready` currently checks Groq configuration directly even though the registry supports other providers.

**37. How is Tavily integrated?**  
The Research Agent uses LangChain's `TavilySearchResults` with advanced search, an included answer, raw content, no images, and a configurable result limit. Results are normalized across Tavily response shapes and enriched with quality, authority, and source-type metadata.

**38. How does the Research Agent generate search queries?**  
It prompts the configured research model with the original question, classified query type, and planned subquestions, asking for a JSON array of two queries. If parsing or the model fails, it uses the original user query.

**39. How many Tavily searches can one request make?**  
At most two logical Tavily searches in the current agent, executed concurrently. If model planning is unavailable or invalid, it performs one search using the original query.

**40. What information is retained from Tavily results?**  
The normalized result can retain title, URL, content/raw content, Tavily score, and answer fields. The agent adds `quality_score`, `authority`, and `source_type=web`, deduplicates by URL, and keeps at most five results in state.

**41. How do Tavily results enter graph state?**  
The Research Agent writes them to `web_results` and writes average source quality to `source_quality`; `gather_evidence` merges those fields into the combined state.

**42. What happens if Tavily fails?**  
Each failed search becomes a zero-score “Web search unavailable” sentinel, and graph-level exceptions are captured as warnings/errors. The local retrieval branch can still complete.

**43. Can the system continue without web search?**  
Yes. The request can set `include_web_search=false`, or a missing Tavily key produces a warning and skips live research. Local vector/keyword retrieval, fact-checking, and synthesis still run.

## Corpus and chunking

**44. What dataset did you use for the retrieval benchmark?**  
Streamed English Wikipedia, dataset version `20220301.en`.

**45. Why did you choose Wikipedia?**  
It is large, diverse, reproducible, openly documented, and has stable article IDs/titles that can produce deterministic source labels. It is appropriate for testing retrieval scale, though not a substitute for domain-specific or freshness evaluation.

**46. How many source documents were processed?**  
15,293 were processed and 802 short/invalid documents were skipped.

**47. How did 15,293 documents become 50,511 chunks?**  
Each article's title and body were normalized and split with the application's recursive token-aware splitter at 256 tokens with 32-token overlap. This produced 50,554 candidate chunks; removing 43 global duplicates left 50,511 unique chunks.

**48. How were duplicate chunks detected?**  
The normalized chunk text was case-folded, SHA-256 hashed, and checked against a global in-memory set during the streaming corpus build.

**49. How many duplicates were removed?**  
43.

**50. How are stable chunk IDs generated?**  
The code SHA-256 hashes `document_id`, `chunk_index`, and normalized chunk text joined with newlines. The same inputs therefore produce the same ID.

**51. What metadata is stored with every chunk?**  
`chunk_id`, `document_id`, source URL, chunk index, token count, dataset name, article title, and document type. The corpus row also stores content and top-level document/chunk identifiers.

**52. What does the corpus manifest contain?**  
Dataset name/version, processed/skipped document counts, created/unique/duplicate chunk counts, total and distributional token statistics, chunk size/overlap, creation timestamp, Git commit, corpus path, and retrieval-query metadata such as count, seed, labeling method, and output path.

**53. How do you verify that more than 50,000 unique chunks actually exist?**  
The manifest records 50,511 unique chunks, and the hard verification script cross-checks the persisted Chroma count, FAISS `ntotal`, FAISS record count, sampled ID/metadata agreement, successful reload, and application-path retrieval from both backends.

**54. What does your 50K evidence gate verify?**  
It requires the manifest, Chroma, FAISS index, and FAISS metadata each to meet the minimum; checks benchmark files; verifies a sampled record matches across stores; and executes real application retrieval from both backends with real corpus metadata. The saved gate reports `defensible: true`.

**55. What chunking algorithm does your application actually use?**  
`RecursiveCharacterTextSplitter` with a tiktoken-based length function and ordered paragraph, newline, sentence-punctuation, word, and character separators. The scale corpus calls this same function with benchmark-specific sizes.

**56. What chunk size do you use?**  
Normal document ingestion defaults to 512 tokens. The 50K Wikipedia benchmark explicitly used 256 tokens.

**57. What chunk overlap do you use?**  
Normal ingestion defaults to 64 tokens. The 50K benchmark used 32 tokens.

**58. How are paragraph and sentence boundaries handled?**  
The splitter tries double newlines first, then single newlines, then `. `, `! `, `? `, spaces, and finally characters. It preserves larger natural boundaries when possible and falls back only when a segment is too large.

**59. Is your implementation true semantic chunking?**  
No. The function is named `semantic_chunk_documents`, but it is boundary-aware recursive token chunking, not embedding-based topic-change detection. I would describe it as token-aware structural chunking.

**60. How do you calculate chunk token count?**  
`tiktoken.encoding_for_model("gpt-3.5-turbo")` counts encoded tokens. If the BPE asset is unavailable, a deterministic regex token-count fallback keeps offline/CI execution working.

## Embeddings and FAISS

**61. Which embedding model do you use?**  
Sentence Transformers `all-MiniLM-L6-v2`.

**62. Where is all MiniLM L6 v2 initialized?**  
Application retrieval lazily initializes it in `retrieval/embeddings.py`. Scale ingestion initializes `SentenceTransformer` in `retrieval/scale_index.py`, with explicit device and batch controls. Redis semantic caching lazily initializes the same model independently.

**63. How did you verify that it produces 384 dimensional vectors?**  
The scale index code inspects the model embedding dimension, writes it to embedding metadata, validates the memory-mapped matrix shape, and the benchmark artifact records `embedding_dimensions: 384`. Tests use real model outputs and validate shape/persistence behavior.

**64. How are embeddings generated in batches?**  
The corpus is streamed into batches, passed to `SentenceTransformer.encode` with normalization enabled, and written into a float32 memory-mapped NumPy matrix. Checkpoint progress is flushed after each batch; the measured run used batch size 128.

**65. Which device was used for your 50K benchmark?**  
CPU only; the artifact reports no GPU.

**66. How long did embedding generation take?**  
2,081.055 seconds, about 34.7 minutes.

**67. What embedding throughput did you achieve?**  
23.411 chunks per second.

**68. How do you avoid recomputing embeddings unnecessarily?**  
The scale builder persists the `.npy` embedding matrix plus metadata and a checkpoint. It reuses the matrix only when model name, count, dimension, and file shape match; interrupted runs resume from the completed row.

**69. How did you integrate FAISS?**  
`FaissVectorStore` implements the same backend interface as Chroma. It embeds/normalizes documents and queries, searches FAISS, and persists `index.faiss` plus ordered `records.json` metadata.

**70. Which FAISS index do you use?**  
`IndexFlatIP`.

**71. Why did you use IndexFlatIP?**  
With L2-normalized vectors, inner product equals cosine similarity. The flat index provides exact nearest-neighbor search and a simple, auditable baseline at 50K scale.

**72. How are vectors normalized?**  
Embeddings are generated with `normalize_embeddings=True`, and the FAISS backend also calls `faiss.normalize_L2` on document batches and query vectors before indexing/search.

**73. Where are FAISS indexes persisted?**  
The default application path is `./faiss_db`. Scale snapshots are under `benchmarks/indexes/faiss_<count>`, including `faiss_50511`.

**74. How is document metadata stored alongside FAISS?**  
An ordered JSON array in `records.json` stores each stable ID, content, and metadata next to `index.faiss`.

**75. How do FAISS IDs map back to document chunks?**  
`IndexFlatIP` returns integer positions. Those positions index the identically ordered `records` list, which supplies the original content and metadata. Stable chunk IDs live inside each record.

**76. How does FAISS survive application restart?**  
On initialization it loads `records.json` and `index.faiss`. It verifies `index.ntotal == len(records)`; if they diverge it deterministically rebuilds and persists the index.

**77. How does deletion work?**  
Records matching explicit IDs or metadata filters are removed, then the index is rebuilt from remaining records and both files are persisted.

**78. Why did you rebuild the FAISS index for deletion?**  
`IndexFlatIP` has no metadata-aware deletion and the application relies on positional alignment with `records.json`. Rebuilding is simple and deterministic at this scale.

**79. How do you verify `faiss.ntotal`?**  
The load path compares it with the record count, the evidence gate reads it directly, and persistence tests reload the backend and verify counts/data after add and delete.

**80. How many vectors are currently indexed?**  
The verified benchmark snapshot contains 50,511 FAISS vectors and 50,511 metadata records. Do not confuse that with the small/default runtime directory; the scale snapshot is the evidence-backed 50K index.

## Chroma, hybrid retrieval, reranking, and benchmark results

**81. How is ChromaDB configured?**  
Through `chromadb.PersistentClient`, telemetry disabled, collection `research_knowledge_base`, the local MiniLM embedding function, and collection metadata `hnsw:space=cosine`.

**82. What distance metric does it use?**  
Cosine distance in an HNSW index. The adapter returns similarity as `1 - distance`.

**83. How is Chroma persisted?**  
The `PersistentClient` writes automatically to `CHROMA_PERSIST_DIR`; normal application default is `./chroma_db`, and benchmark snapshots use size-specific directories.

**84. How many chunks are stored?**  
The verified `chroma_50511` benchmark collection stores 50,511 chunks. The ordinary default collection can be empty until documents are ingested, so I always name which collection I mean.

**85. What metadata does Chroma store?**  
For the scale corpus it stores the same per-chunk metadata: stable chunk ID, document ID, source URL, chunk index, token count, dataset, title, and document type, along with document text and ID.

**86. How is the Chroma collection loaded after restart?**  
Creating `PersistentClient` at the same path and calling `get_or_create_collection` with the same name reopens the persisted collection.

**87. How do you switch between Chroma and FAISS?**  
Set `VECTOR_BACKEND=chroma` or `faiss` and configure its persist directory. `get_vector_store` validates the value and returns the matching implementation behind one interface.

**88. Walk me through the local retrieval pipeline.**  
The Retrieval Agent increments its attempt count, starts vector and keyword retrieval in two threads, records their timings, merges candidates, removes keyword duplicates already returned by vector search, optionally calls Cohere, and keeps the top five by default.

**89. How does vector retrieval work?**  
The query is embedded with MiniLM, normalized for FAISS, and searched against the selected backend for ten candidates by default. Results return content, metadata, similarity score, and backend mode.

**90. How does keyword retrieval work?**  
Terms longer than two characters are case-folded. The code scans stored record text, counts term-presence matches, computes a simple normalized score, sorts descending, and returns up to ten candidates.

**91. How are results merged?**  
Vector results are kept first. Keyword results whose exact content is not already present are appended. The combined list is reranked if policy/credentials allow; otherwise it is truncated.

**92. How are duplicate results removed?**  
At query time, exact content equality prevents keyword candidates duplicating vector candidates. At corpus-build time, normalized case-folded content hashes remove global duplicates.

**93. How many candidates are initially retrieved?**  
Up to ten vector and ten keyword candidates, so up to twenty before cross-mode deduplication. `MAX_RETRIEVAL_RESULTS` is configurable.

**94. How is Cohere reranking integrated?**  
`cohere.Client.rerank` uses `rerank-english-v3.0`, sends the query and candidate texts, asks for the configured top N, then attaches relevance scores and sorts them. In `auto` mode it runs only when a key exists and there is more than one candidate.

**95. How many candidates are retained after reranking?**  
Five by default through `RERANK_TOP_K`.

**96. What happens if Cohere is unavailable?**  
If no key is configured or policy does not require reranking, the system returns the first top-K merged candidates. If a configured Cohere call throws, the Retrieval Agent catches the broader retrieval exception and returns an error sentinel; that could be improved by isolating reranker failure and preserving candidates.

**97. How does the application decide which vector backend to use?**  
It reads `VECTOR_BACKEND`, defaults to `chroma`, validates `chroma|faiss`, and includes backend name/persist paths in its singleton signature so configuration changes rebuild the backend instance.

**98. How did you benchmark ChromaDB and FAISS?**  
I used the same precomputed 384-dimensional embeddings and the same 200 seeded Wikipedia title-to-article queries at 10K, 25K, and 50,511 vectors. After warm-ups, the harness measured build/persistence/reload time, index size, memory, top-5/10/20 latency distributions, label-based hit metrics, MRR, and cross-backend Jaccard overlap.

**99. Why did you benchmark 10K, 25K, and 50K?**  
Those checkpoints show scaling behavior rather than one favorable endpoint: small, mid-size, and the target evidence threshold. They reveal different build, storage, exact-search, and approximate-search trends.

**100. How many benchmark queries were used?**  
200.

**101. What hardware was used?**  
Windows, Python 3.10, an Intel64 Family 6 Model 158 CPU, 8 logical CPUs, about 8.42 GB RAM, and no GPU.

**102. What was FAISS Recall@10 at 50K?**  
Standard chunk Recall@10 was not measured in the saved run. The saved 0.955 field is correctly interpreted as article-label Hit Rate@10: 95.5% of 200 queries returned at least one chunk from the labeled source article in the top ten.

**103. What was FAISS Recall@5?**  
Standard chunk Recall@5 is also unknown for that saved run. The corresponding article-label Hit Rate@5 was 0.94.

**104. What was FAISS MRR?**  
0.8849 at 50,511 vectors.

**105. What was FAISS p50 retrieval latency?**  
5.3493 ms for top-10 retrieval at 50,511 vectors.

**106. What was FAISS p95 retrieval latency?**  
9.3436 ms for top-10 retrieval at 50,511 vectors.

**107. What was Chroma Recall@10?**  
Standard chunk Recall@10 was not measured in the legacy artifact. Chroma's article-label Hit Rate@10 was 0.765.

**108. What was Chroma p50 retrieval latency?**  
2.4566 ms for top-10 retrieval at 50,511 vectors.

**109. Why did FAISS have higher recall?**  
I would not call the saved metric recall. FAISS had higher article-label hit rate, plausibly because exact flat search considered every normalized vector while Chroma used approximate HNSW. The benchmark does not prove a single causal explanation.

**110. Why was Chroma faster at 50K in your experiment?**  
Chroma's HNSW is approximate and can search a graph subset, while `IndexFlatIP` scans all 50,511 vectors exactly. At this size and on this hardware, that made HNSW's top-10 latency lower.

**111. Why was the persisted Chroma database larger?**  
Chroma persists HNSW graph structures, SQLite/collection state, documents, IDs, and metadata. The FAISS binary is a compact flat vector matrix, with metadata separately stored as JSON.

**112. How was Top-K overlap measured?**  
For each query and K, the harness compared the sets of returned stable chunk IDs with Jaccard similarity, `|A intersection B| / |A union B|`, then averaged across queries. At 50,511 and K=10 the mean was 0.7637.

**113. What limitations does your retrieval benchmark have?**  
It uses one corpus snapshot, one embedding model, one CPU machine, one seeded set of 200 queries, and title-to-article labels rather than exhaustive human relevance judgments. The legacy artifact reports hit rate under old `recall_at_*` field names, Cohere was not benchmarked, and results may not transfer to private/domain corpora.

**114. Why are article-title-based queries a limitation?**  
Titles often lexically match their own articles and represent navigational lookup more than difficult open-ended research. The labels identify source articles, not every relevant chunk or all acceptable evidence, so they can overstate general retrieval quality.

## Semantic cache

**115. How did you implement semantic caching?**  
Redis stores a scoped normalized-query fingerprint, its MiniLM embedding, and the full serialized answer. Lookup scans cache entries, first enforces exact compatibility on protected scope fields, then selects the highest dot-product similarity between normalized embeddings.

**116. What similarity threshold is configured?**  
0.92 by default.

**117. Which embedding model is used for cache lookup?**  
`all-MiniLM-L6-v2`, independently lazy-loaded by the cache.

**118. What exactly gets cached?**  
The complete API response dictionary, including answer, citations/evidence, confidence, warnings, agent steps, quality fields, and related metadata, plus the fingerprint and fingerprint embedding.

**119. What is the TTL?**  
3,600 seconds, or one hour, by default.

**120. How is the semantic cache key generated?**  
The API creates a canonical JSON fingerprint containing normalized query, protected numbers/entities, model, knowledge-base version, answer style, and web/vector flags. Redis uses the MD5 of that fingerprint only as a compact key; semantic matching uses the stored MiniLM embedding.

**121. How do request options influence cache reuse?**  
Answer style, web enabled, vector enabled, synthesis model, and knowledge-base version must match exactly before semantic similarity is considered.

**122. How are dates and numbers protected from false semantic matches?**  
Numbers are extracted into a protected list and capitalized entity phrases are extracted before query case-folding. Both lists must match, preventing queries such as 2025 versus 2026 or Microsoft versus Google from sharing entries.

**123. What happens if Redis is unavailable?**  
Cache get records a miss and returns `None`; set silently no-ops; stats return zero. The pipeline continues uncached. Redis is classified as degradable rather than critical.

**124. How did you benchmark caching?**  
The harness ran the same ordered ten-query live workload once with cache disabled and once enabled, counted logical external calls, measured latency, and labeled expected reuse/false matches. It observed three hits and 34.09% total-call reduction, but provider rate limits caused synthesis fallbacks.

**125. Why are you not claiming 35 percent API reduction?**  
Because that run is explicitly `valid_for_resume_claim: false`: Groq rate limits changed the workload and caused fallback answers. The observed 34.09% call-attempt reduction is diagnostic, not a defensible production claim.

## Native streaming and WebSockets

**126. How did you implement genuine token streaming?**  
After evidence and fact-checking, `stream_pipeline` calls the model provider's async streaming API and yields every non-empty provider delta immediately. It accumulates deltas only to construct final state after the stream ends.

**127. Which provider streaming API is used?**  
For Groq it is `ChatGroq.astream`. OpenAI-compatible adapters use `ChatOpenAI.astream`; OpenCode exposes the same application-level async iterator.

**128. How does `astream` work in your provider abstraction?**  
Each provider iterates its underlying async stream, extracts `chunk.content`, converts non-empty content to text, and yields it. This gives `stream_pipeline` a provider-neutral `AsyncIterator[str]`.

**129. What WebSocket events are emitted?**  
Normal streaming emits retrieval stage started/complete, synthesis stage started, multiple `{type: token, delta: ...}` events, then one `complete` event. Cache hits emit cache-stage hit then complete. Validation, guardrail, timeout, and pipeline failures emit `error` events.

**130. How is time to first token measured?**  
The code records the first non-empty provider delta time. It reports both synthesis-only TTFT and request-start-to-first-token `time_to_first_token_ms`.

**131. How do you prove that output is streamed before completion?**  
Tests inject a fake provider that yields multiple chunks and assert token events arrive in order before `complete`; the API WebSocket test verifies those real stream events are forwarded before completion.

**132. What happens when the client disconnects?**  
`WebSocketDisconnect` is re-raised from the inner loop and caught by the outer handler, which exits without trying to send more events. Cancellation is also re-raised.

**133. How do you handle WebSocket errors?**  
Invalid JSON/schema input gets an error and the socket remains available for another request. Guardrail blocks, prompt injection, pipeline timeout, and general pipeline errors have distinct error messages/codes; disconnects end cleanly.

## FastAPI, security, guardrails, and health

**134. Which FastAPI routes exist?**  
Root health routes are `/health`, `/health/live`, and `/health/ready`. Under `/api/v1`: `/query`, `/ws/query`, `/ingest`, `/upload`, `/documents`, `/retrieval/stats`, `/documents/{filename}` DELETE, `/evaluate`, `/cache/stats`, `/metrics` GET/DELETE, `/export/{session_id}`, `/sessions`, `/sessions/{session_id}` GET/DELETE, `/health/providers`, `/health/readiness`, and `/cache/clear` DELETE. The UI is mounted at `/`.

**135. What request and response schemas exist?**  
Pydantic schemas include `QueryRequest`, `ResearchResponse`, citation/evidence/agent-step/claim-check models, ingest request/response, document info, evaluation response, cache stats, provider health, retrieval/readiness stats, and session summary/detail.

**136. How is Pydantic used?**  
It validates query length/options, normalizes whitespace, constrains answer styles, bounds confidence values, validates uploads and API responses, and validates structured synthesis output from model JSON.

**137. How are exceptions converted into API errors?**  
Expected failures raise `HTTPException` with 4xx/5xx codes, pipeline timeout becomes 504, and a global exception handler returns a sanitized 500 with path/request ID and hides details unless debug mode is enabled.

**138. What health endpoints exist?**  
Basic `/health`, liveness `/health/live`, deployment readiness `/health/ready`, and richer `/api/v1/health/providers` plus `/api/v1/health/readiness`.

**139. What is checked by the readiness endpoint?**  
`/health/ready` evaluates critical model-provider configuration and vector-store status and reports degradable/optional dependencies. The richer API readiness also reports provider configuration, retrieval statistics, and cache statistics. Redis/Tavily are degradable, Cohere/MLflow/LangSmith optional.

**140. What is checked by the liveness endpoint?**  
Only that the application process can serve a request; it returns `{"status":"alive"}` and does not call external dependencies.

**141. How is request tracing implemented?**  
Middleware accepts or generates `X-Request-ID`, stores it in a context variable used by structured logging, adds it to responses, and includes it in error payloads. LangChain tracing can be enabled for model/tool runs, but the request ID is not explicitly attached to LangSmith run metadata in current code.

**142. Where are NeMo Guardrails applied?**  
`apply_input_guardrails` is called on cache misses in both REST and WebSocket query paths before the LangGraph pipeline. It is not applied to cached responses or final model output.

**143. What checks are currently configured?**  
NeMo configuration targets harmful content, PII, off-topic requests, jailbreaks, and sensitive misinformation. Independently, regex rules score common prompt-injection phrases and block when at least two patterns match.

**144. Are output guardrails implemented?**  
Not through NeMo. Output protection currently consists of deterministic email and phone redaction plus synthesis instructions/structured validation. I would not claim full NeMo output rails.

**145. What happens when the guardrail service fails?**  
`apply_input_guardrails` catches the exception and returns safe, so the request continues.

**146. Does the application fail open or fail closed?**  
NeMo guardrail initialization/execution fails open. The separate deterministic injection check fails closed only when two or more configured patterns match.

**147. What other deterministic security checks exist?**  
Prompt-injection regex scoring, output PII redaction, query length/schema validation, upload size/type/path confinement, admin-key protection for mutation endpoints, rate limiting, CORS configuration, safe error hiding, and security headers (`nosniff`, frame deny, strict referrer policy).

## LangSmith, MLflow, and RAGAS

**148. How is LangSmith configured?**  
With `LANGCHAIN_API_KEY`, `LANGCHAIN_TRACING_V2`, and `LANGCHAIN_PROJECT` (default `agentic-ai-research-assistant`). `observability/langsmith_tracer.py` can initialize a client, while LangChain integrations perform automatic tracing when environment tracing is active. That setup module is not explicitly imported by the API entrypoint, so the environment variables are the effective integration path.

**149. Which operations are traced?**  
When LangChain tracing is enabled, LangChain model and tool executions can be traced, including ChatGroq and Tavily calls and graph-related LangChain operations. Custom Redis, FAISS keyword scans, and arbitrary Python timings are not automatically LangSmith spans unless wrapped.

**150. What can you inspect inside a trace?**  
Inputs, outputs, model/tool calls, timing, errors, nesting, and token/provider metadata exposed by LangChain. Source evidence and prompts passed to fact-check/synthesis can also appear, so tracing should be treated as sensitive operational data.

**151. How are request IDs correlated with traces?**  
They currently are not explicitly correlated. Request IDs are in application logs and response headers, but no code attaches `request_id_var` as LangSmith metadata/tag. That is a clear improvement opportunity.

**152. How would you debug a bad answer using LangSmith?**  
Find the run by time/query, inspect research planning and Tavily output, local retrieval candidates, fact-check input/output, and synthesis prompt/output, then compare those with application request-ID logs and agent timings. Because request IDs are not yet tagged into traces, correlation may require timestamp/query matching.

**153. How did you integrate MLflow?**  
A secret-filtering `MLflowTracker` creates or finds an experiment, logs safe parameters plus Git commit, numeric metrics, and copied artifacts. It supports local file or server tracking and is used by vector, retrieval, latency, cache, model-capability, and end-to-end evaluation harnesses.

**154. What experiment names exist?**  
The default is `agentic-research-assistant`; the 50K scale benchmark uses `agentic-rag-vector-scale`. Local `mlruns` contains corresponding experiment IDs plus the MLflow default experiment.

**155. What parameters are logged?**  
Depending on the harness: backend, vector count, index type, dataset/model, query count, top-K, repetitions, cache threshold, model capability, pipeline mode, provider/model IDs, vector path, evaluation settings, and Git commit. Keys whose names look sensitive are filtered.

**156. What metrics are logged?**  
Vector build/reload/persistence/size/memory and latency/quality metrics; retrieval backend timings/overlap; cache hit/call-reduction diagnostics; live completion/TTFT percentiles; model-availability flags; and RAGAS aggregate means when a strict run enables MLflow.

**157. What benchmark artifacts are logged?**  
JSON benchmark/quality results, cache/retrieval/latency/model comparison JSON, and strict evaluation JSON/CSV/Markdown/case files where enabled.

**158. What MLflow runs were created?**  
The scale artifact records six run IDs, one for each backend/size pair. Separate saved artifacts record retrieval run `1b395b6d66ce4e7592149cabbbb6abde` and latency run `c27ace7812cd469c9c10634e3f3faa51`; additional local experiment runs exist for tests and other harnesses.

**159. How is Git commit information recorded?**  
The tracker calls `git rev-parse HEAD`, adds `git_commit` to safe parameters, and returns `unknown` if Git is unavailable. Corpus and benchmark manifests also store commit `41776892afc783be2cca3e12bde9b8a8c588251a` for the saved run, plus dirty-state information in strict evaluation artifacts.

**160. How are retrieval experiments compared?**  
They use the same corpus embeddings and query labels, log backend/index parameters and metrics to MLflow, persist machine-readable JSON/CSV, and compute cross-backend top-K Jaccard overlap. This permits comparisons by size, backend, K, latency, storage, memory, and label-based quality.

**161. How is RAGAS integrated?**  
There are two paths: a lightweight `/evaluate` helper that defaults to deterministic heuristics unless `EVALUATION_BACKEND=ragas`, and a strict `evaluation.e2e_rag_eval` harness that runs the real LangGraph pipeline, supplies explicit evaluator LLM/embeddings to RAGAS 0.1.21, rejects fallbacks/empty/NaN cases, checkpoints every case, and emits validity verdicts.

**162. Which RAGAS metrics are supported?**  
Faithfulness, answer relevancy, context precision, and context recall.

**163. Where are evaluation results stored?**  
The simple evaluator can write `evaluation/ragas_results.csv`. The strict harness stores case JSONL, checkpoint JSONL, aggregate JSON/CSV, Markdown report, and a latest pointer under `evaluation/results` or a specified output directory.

**164. Is RAGAS always used or optional?**  
Optional for the application endpoint, which defaults to heuristic evaluation. The strict end-to-end harness requires genuine RAGAS and fails cases rather than silently substituting heuristic scores.

**165. What evaluation dataset is used?**  
The strict dataset is `evaluation/e2e_rag_dataset.json`: 20 fixed, human-curated cases derived from the persisted Wikipedia 20220301.en corpus, comprising 16 factual-retrieval and 4 long-context cases. The older `evaluation/test_queries.json` contains ten generic cases with empty generated answers/contexts and is used by the lightweight evaluator.

**166. How would you reproduce an evaluation run?**  
Use the documented `python -m evaluation.e2e_rag_eval` command with explicit mode, provider, generation/evaluator models, FAISS 50,511 path, output directory, bounded retries/timeouts, `--verify-tests`, and `--resume`. The valid 20-case local artifact achieved mean faithfulness 0.9295, answer relevancy 0.8214, context precision 0.9850, and context recall 0.9500, but it used the same OpenCode Nemotron model for generation and judging—a disclosed limitation.

## Containers, CI, and Kubernetes

**167. How is the application containerized?**  
A Python 3.11 slim image installs build tools and requirements, copies the repository, creates persistent directories, switches to non-root UID 10001, exposes port 8000, and runs Uvicorn with graceful shutdown.

**168. What services exist in Docker Compose?**  
`app`, Redis 7.2 Alpine, and MLflow 2.16.2 with SQLite backend/artifact storage.

**169. How is Redis configured?**  
Compose uses a persistent named volume. The included configuration enables AOF, periodic save, and `allkeys-lru`, although Compose currently does not mount/pass that `redis.conf`, so the running container uses image defaults unless Compose is adjusted.

**170. How are environment variables passed?**  
Compose passes API keys, model roles, service URLs, backend paths, limits, and evaluation settings from the shell/`.env`, with safe defaults for non-secrets. Kubernetes uses a ConfigMap for non-secrets and Secret references for credentials/URLs.

**171. What does GitHub Actions validate?**  
It installs dependencies, runs Ruff, compileall, the full pytest suite, and `pip-audit`; builds the Docker image; validates Kubernetes YAML through tests; and provides a manual live model benchmark job.

**172. Which tests run automatically?**  
All pytest tests run in the main CI job, plus the Kubernetes tests in their own job. Current local result is 52 passed and 1 skipped.

**173. Why are the 50K benchmarks not executed on every CI run?**  
They require downloading/processing a large corpus, generating 50,511 embeddings, building two persistent indexes, and running 200-query multi-size measurements. The measured embedding step alone took about 35 minutes and artifacts are large, so CI runs contract/evidence tests instead.

**174. How is secret scanning performed?**  
There is no dedicated secret-scanning action in the current CI workflow. It uses GitHub secret injection for the manual live job and filters sensitive MLflow parameter names, but `pip-audit` scans dependencies—not secrets. I would state this gap honestly and add Gitleaks or GitHub secret scanning.

**175. Which Kubernetes manifests did you create?**  
Namespace, ConfigMap, Secret example, Deployment, Service, NGINX Ingress, HPA, PodDisruptionBudget, and an RWX FAISS PVC example.

**176. What does your Deployment configure?**  
Two replicas, rolling updates with zero unavailable, non-secret/secret environment injection, startup/readiness/liveness probes, resource requests/limits, graceful shutdown, and a read-only FAISS volume.

**177. What readiness probe is configured?**  
HTTP GET `/health/ready` every 10 seconds with a 5-second timeout.

**178. What liveness probe is configured?**  
HTTP GET `/health/live` every 15 seconds with a 3-second timeout.

**179. What startup probe is configured?**  
HTTP GET `/health/live` every 5 seconds with failure threshold 24, allowing up to roughly 120 seconds for startup.

**180. How is autoscaling configured?**  
HPA v2 scales from 2 to 8 replicas at 70% average CPU utilization and uses a 300-second scale-down stabilization window.

**181. What does the PodDisruptionBudget do?**  
It requires at least one matching application pod to remain available during voluntary disruptions.

**182. How are secrets handled?**  
The Deployment reads Groq, Tavily, Cohere, Redis, optional LangSmith, and optional MLflow values from a Kubernetes Secret. Only a placeholder example is committed; real secrets should be created out of band.

**183. How is WebSocket ingress configured?**  
NGINX ingress disables proxy buffering and sets 3,600-second read/send timeouts. Standard NGINX WebSocket upgrade handling applies to the prefix route.

**184. Why is the FAISS index mounted read only?**  
The index is treated as an immutable versioned snapshot shared by replicas. Read-only mounting prevents accidental divergence or concurrent writes from application pods.

**185. How would multiple replicas access FAISS?**  
Each replica memory-loads the same files from a ReadWriteMany PVC mounted read-only. New indexes should be built separately and rolled out as immutable versions, not mutated by serving pods.

**186. Did you actually deploy the application to Kubernetes?**  
No. The repository contains production-oriented manifests and passing YAML contract tests, but no verified cluster deployment.

**187. What parts of Kubernetes were validated versus deployed?**  
YAML parsing and contracts for replicas, rollout strategy, probes, resources, secrets, HPA, PDB, Service, WebSocket ingress, and read-only storage were tested. `kubectl` dry-run, image pull, PVC provisioning, ingress behavior, autoscaling, and live traffic were not validated on a cluster.

## Performance and failure modes

**188. What was your measured local FAISS RAG latency?**  
For five warm samples, completion p50/p95 was 3,465.06/4,124.22 ms and request-level TTFT p50/p95 was 3,296.10/4,018.92 ms.

**189. What was your web RAG latency?**  
Completion p50/p95 was 27,326.64/28,582.06 ms; TTFT p50/p95 was 27,222.65/28,148.69 ms.

**190. What was your full workflow latency?**  
Completion p50/p95 was 27,056.69/27,702.00 ms.

**191. What was your full workflow TTFT?**  
25,840.13 ms p50 and 26,677.36 ms p95.

**192. Why is the web path significantly slower?**  
It adds an LLM query-planning call plus one or two live Tavily advanced searches and network/provider latency. Those steps dominate the local millisecond-scale vector search.

**193. What optimizations did you implement?**  
Concurrent web/local evidence collection, concurrent vector/keyword search, up to two concurrent Tavily searches, persistent model/store clients, precomputed reusable embeddings, configurable reranking, bounded prompt context, Redis fast path, and immediate native provider streaming.

**194. Which operations now execute in parallel?**  
Web versus local retrieval, vector versus keyword retrieval, and the two planned Tavily searches. Strict evaluation can also use configured RAGAS workers, but that is offline evaluation rather than one production request.

**195. What remains the main latency bottleneck?**  
Live web research and generative provider calls—especially planning, Tavily, fact-check, and time until synthesis begins—not FAISS retrieval.

**196. Why did you remove the sub-3-second resume claim?**  
Because measured full-workflow p50 was about 27 seconds and even local FAISS RAG p50 was about 3.47 seconds. The claim was contradicted by evidence.

**197. What happens if Groq fails?**  
No automatic provider switch occurs. Research uses the original query, fact-check uses deterministic evidence-presence fallback, synthesis returns a transparent fallback, errors/warnings are recorded, and readiness reports the model dependency unavailable/missing.

**198. What happens if Tavily fails?**  
The web branch produces a zero-score error sentinel/warning while local retrieval continues. The final response can be generated from local evidence in degraded mode.

**199. What happens if Cohere fails?**  
Without a key it is skipped cleanly. A thrown call is currently caught at Retrieval Agent scope and can turn local retrieval into an error sentinel, so isolating rerank failure is a known robustness improvement.

**200. What happens if Redis fails?**  
Cache operations fail open: lookup becomes a miss, writes no-op, stats return zero, and the full pipeline still runs.

**201. What happens if MLflow fails?**  
Application serving is unaffected because MLflow is optional. Benchmark/evaluation harnesses either receive no run ID or record an MLflow error while preserving primary filesystem artifacts.

**202. What happens if LangSmith fails?**  
Tracing is disabled/unavailable, but application logic still runs. LangSmith is classified optional.

**203. How do you distinguish critical dependencies from optional ones?**  
`dependency_health` labels the model provider and vector store critical; Redis and Tavily degradable; Cohere, MLflow, and LangSmith optional. Readiness blocks on unavailable critical dependencies, not optional ones.

**204. What does degraded mode mean in your application?**  
The API can still serve but with reduced capability—for example, no cache, no live web, no reranking, no tracking, or a deterministic/model fallback. Warnings and agent errors expose what was lost.

**205. How do you prevent retry storms?**  
Retries are bounded: model clients default to two, OpenCode server waits are capped, the pipeline has a hard deadline, and strict evaluation has explicit retry counts, pacing, and maximum waits. There is no unbounded graph loop. The app does not yet implement a shared circuit breaker, so that would be the next protection at high concurrency.

## Tests, artifacts, and reproduction

**206. How many tests currently pass?**  
Fresh local run: 52 passed, 1 skipped, in 11.34 seconds.

**207. What tests verify FAISS?**  
Tests cover persistence, metadata, deletion/rebuild, backend selection, shared precomputed embeddings, reload, read-only memory-mapped input, and the persisted 50K evidence gate.

**208. What tests verify native streaming?**  
One test verifies provider chunks are emitted before completion by `stream_pipeline`; an API test verifies WebSocket token-event ordering and forwarding before the complete event.

**209. What tests verify the 50K claim?**  
Manifest validation refuses insufficient counts, and the persisted-scale test invokes the evidence logic to check Chroma/FAISS/records counts, sampled metadata, benchmark artifacts, and application retrieval.

**210. What tests verify chunk deduplication?**  
`test_stable_chunk_ids_and_global_deduplication` builds a controlled corpus with repeated content and checks deterministic IDs and global duplicate removal.

**211. What tests verify stable IDs?**  
The same scale-retrieval test regenerates identical inputs and verifies stable SHA-256 IDs; query-label tests also rely on stable corpus IDs.

**212. What tests verify backend persistence?**  
FAISS persistence/deletion tests and the shared-precomputed-embeddings test close/reload both Chroma and FAISS and verify records/results survive. The hard 50K test checks persisted full-size stores.

**213. What tests verify WebSocket ordering?**  
`test_websocket_forwards_real_stream_events_before_complete` plus the lower-level `test_stream_pipeline_emits_provider_chunks_before_completion`.

**214. What benchmark artifacts exist?**  
Corpus/claim manifests, query labels, vector benchmark JSON/CSV, retrieval-quality JSON/CSV, plots for build and latency scaling, retrieval-backend, semantic-cache, latency, model-capability/A-B artifacts, MLflow runs, and strict RAGAS case/checkpoint/summary/report files. The large reproducible chunk JSONL and mutable indexes are intentionally gitignored.

**215. How can an interviewer reproduce your results?**  
Create the pinned virtual environment, install `requirements.txt`, run `pytest -q`, then follow `docs/50K_RETRIEVAL_BENCHMARK.md`: prepare the Wikipedia corpus, build both backends at 10K/25K/50,511, run the 200-query benchmark, generate plots, and run the evidence gate. For answer quality, follow `docs/E2E_RAG_EVALUATION.md` with explicit provider/model IDs and `--verify-tests --resume`. Reproduction requires provider access and substantial time/storage; model catalogs and rate limits can change.

## Claim-safe summary

The most defensible headline is: I built and tested a bounded multi-agent RAG system with parallel web/local evidence collection, Chroma and exact FAISS retrieval, Redis semantic caching, real provider token streaming, experiment tracking, and production-oriented deployment manifests. I processed 15,293 Wikipedia articles into 50,511 unique chunks and verified 50,511 persisted vectors in both stores. On 200 title-to-article queries, FAISS achieved 95.5% article-label Hit Rate@10 and 0.8849 MRR, with 5.3493 ms p50 top-10 latency. I also completed a genuine 20-case local RAGAS evaluation, but disclose that generation and judging used the same model and the dataset covers Wikipedia factual/long-context cases rather than all real-world failure modes.
