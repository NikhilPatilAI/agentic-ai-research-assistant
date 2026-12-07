"""
Shared state schema passed between all agents in the LangGraph pipeline.
Every agent reads from and writes to this TypedDict.
"""

import operator
from typing import Annotated, List, TypedDict

from langchain_core.messages import BaseMessage


class AgentState(TypedDict, total=False):
    # Original user query
    query: str

    # Web search results from Research Agent
    web_results: List[dict]

    # Retrieved chunks from vector store after reranking
    retrieved_chunks: List[dict]

    # Fact-check result: True if grounded, False if hallucination detected
    is_grounded: bool
    grounding_sources: List[str]

    # Final synthesized answer
    final_answer: str
    citations: List[str]
    confidence_score: float
    key_facts: List[str]
    follow_up_questions: List[str]
    subquestions: List[str]
    evidence: List[dict]
    warnings: List[str]
    agent_timings: dict
    agent_statuses: dict
    agent_errors: dict

    # Agent message history for LangGraph
    messages: Annotated[List[BaseMessage], operator.add]

    # Metadata
    query_type: str
    answer_style: str
    source_quality: float
    cache_hit: bool
    total_tokens_used: int
    latency_ms: float
    retrieval_attempts: int
    include_web_search: bool
    include_vector_search: bool

    # Every key a node writes must be declared here: LangGraph drops undeclared keys.
    # (`timings` was missing, so stage timings and `reranker_applied` silently vanished.)
    timings: dict

    # Agentic graph (router + tool-calling research + bounded self-correction loop)
    graph_mode: str  # "agentic" or "linear"
    route: str  # "local_only" or "web_and_local"
    route_reason: str
    search_query: str  # query used for the current research pass (rewritten on loops)
    tool_calls: List[dict]  # name, args, loop, result_count, latency_ms, error
    loop_count: int  # completed rewrite-and-retrieve loops
    max_loops: int
    factcheck_verdict: str  # "sufficient" | "insufficient" | "contradicted"
    factcheck_missing: str  # what the fact check said was missing or conflicting
    answer_refused: bool  # True when the graph answered "I don't know"
    llm_calls: dict  # node name -> number of LLM calls
    retrieval_mode: str  # "dense" or "hybrid"
    reranker: str  # "none", "cross_encoder" or "cohere"
