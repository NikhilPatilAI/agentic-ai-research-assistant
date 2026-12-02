"""
Pydantic models for all API request/response schemas.
Enforces structured outputs from the LLM synthesis agent.
"""

from typing import Literal, List, Optional

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=10, max_length=1000)
    session_id: Optional[str] = None
    answer_style: Literal["concise", "detailed", "bullets", "report"] = "concise"
    include_web_search: bool = True
    include_vector_search: bool = True
    stream: bool = True

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("Query cannot be empty.")
        return normalized


class Citation(BaseModel):
    title: str
    url: str
    source_type: str
    quality_score: float = 0.0


class EvidenceSource(BaseModel):
    id: str
    title: str
    url: str = ""
    source_type: str
    quality_score: float = 0.0
    authority: str = "unknown"
    freshness: str = "unknown"
    excerpt: str = ""


class AgentStep(BaseModel):
    name: str
    status: str
    detail: str = ""
    latency_ms: float = 0.0


class ClaimCheck(BaseModel):
    claim: str
    status: str
    sources: List[str] = Field(default_factory=list)


class ResearchResponse(BaseModel):
    session_id: Optional[str] = None
    query: str
    query_type: str = "factual"
    answer_style: str = "concise"
    subquestions: List[str] = Field(default_factory=list)
    answer: str
    key_facts: List[str] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    evidence: List[EvidenceSource] = Field(default_factory=list)
    follow_up_questions: List[str] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    source_quality: float = Field(default=0.0, ge=0.0, le=1.0)
    cache_hit: bool = False
    latency_ms: float
    warnings: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    confidence_explanation: str = ""
    cost_estimate: dict = Field(default_factory=dict)
    agent_steps: List[AgentStep] = Field(default_factory=list)
    claim_checks: List[ClaimCheck] = Field(default_factory=list)
    answer_quality: dict = Field(default_factory=dict)
    ragas_scores: Optional[dict] = None
    # How the agentic graph reached this answer (empty for cached answers from older versions).
    graph_mode: str = ""
    route: str = ""
    route_reason: str = ""
    tool_calls: List[dict] = Field(default_factory=list)
    loop_count: int = 0
    factcheck_verdict: str = ""
    answer_refused: bool = False
    llm_calls: dict = Field(default_factory=dict)


class IngestRequest(BaseModel):
    file_paths: List[str] = Field(..., min_length=1, max_length=25)


class IngestResponse(BaseModel):
    chunks_ingested: int
    status: str


class DocumentInfo(BaseModel):
    name: str
    path: str
    size_bytes: int
    modified_at: float


class EvaluationResponse(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    mean_score: float
    evaluation_method: str = "heuristic_fallback"
    sample_count: int = 0
    warnings: List[str] = Field(default_factory=list)


class CacheStats(BaseModel):
    total_cached_queries: int
    ttl_seconds: int
    similarity_threshold: float
    hits: int = 0
    misses: int = 0
    hit_rate: float = 0.0


class ProviderStatus(BaseModel):
    name: str
    configured: bool
    status: str
    detail: str = ""


class ProviderHealthResponse(BaseModel):
    providers: List[ProviderStatus]


class RetrievalStats(BaseModel):
    collection_name: str
    chunk_count: int
    document_count: int
    uploaded_file_count: int
    status: str


class ReadinessResponse(BaseModel):
    status: str
    providers: List[ProviderStatus]
    retrieval: RetrievalStats
    cache: dict = Field(default_factory=dict)


class SessionSummary(BaseModel):
    id: str
    title: str
    created_at: float
    updated_at: float
    turn_count: int


class SessionDetail(BaseModel):
    id: str
    title: str
    created_at: float
    updated_at: float
    turns: List[dict] = Field(default_factory=list)
