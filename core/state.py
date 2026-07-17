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
