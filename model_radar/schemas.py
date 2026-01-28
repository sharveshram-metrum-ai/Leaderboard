"""
schemas.py - Pydantic models for the Model Radar pipeline.

All data flowing through the pipeline is strongly typed.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    """Return current UTC time as timezone-aware datetime.
    
    Replaces deprecated datetime.utcnow() which returns naive datetimes.
    All timestamps in the pipeline should be timezone-aware UTC.
    """
    return datetime.now(timezone.utc)


# ─────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────

class DataSource(str, Enum):
    """Where the model was discovered."""
    HUGGINGFACE = "huggingface"
    GITHUB = "github"


class BenchmarkPriority(str, Enum):
    """LLM-assigned benchmark priority."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ModelCategory(str, Enum):
    """Final categorization after ranking."""
    BENCHMARK = "benchmark"
    WATCH = "watch"
    IGNORE = "ignore"


class HardwareTier(str, Enum):
    """Target hardware for inference."""
    RTX6000 = "RTX6000"
    H200 = "H200"
    B200 = "B200"
    UNKNOWN = "unknown"


# ─────────────────────────────────────────────────────────────
# Raw Model Data (from sources)
# ─────────────────────────────────────────────────────────────

class RawModelData(BaseModel):
    """
    Raw model metadata as fetched from a data source.
    This is the input to the heuristics stage.
    """
    model_id: str = Field(..., description="Unique identifier (e.g., 'meta-llama/Llama-2-7b')")
    source: DataSource
    author: Optional[str] = None
    model_name: str
    
    # Metadata
    tags: list[str] = Field(default_factory=list)
    pipeline_tag: Optional[str] = None  # HuggingFace task type
    license: Optional[str] = None
    
    # Popularity metrics
    downloads: int = 0
    likes: int = 0
    trending_score: Optional[float] = None
    
    # Technical details
    parameter_count: Optional[int] = None  # Raw count, not billions
    architecture: Optional[str] = None
    
    # Timestamps (all timezone-aware UTC)
    created_at: Optional[datetime] = None
    last_modified: Optional[datetime] = None
    fetched_at: datetime = Field(default_factory=_utc_now)
    
    # Raw config if available
    config: Optional[dict] = None

    @property
    def parameters_billions(self) -> Optional[float]:
        """Convert parameter count to billions."""
        if self.parameter_count is None:
            return None
        return self.parameter_count / 1_000_000_000


# ─────────────────────────────────────────────────────────────
# Filtered Model (after heuristics)
# ─────────────────────────────────────────────────────────────

class HeuristicScores(BaseModel):
    """Breakdown of heuristic scoring components."""
    size_fit: float = Field(0.0, ge=0.0, le=1.0)
    trend_momentum: float = Field(0.0, ge=0.0, le=1.0)
    architecture: float = Field(0.0, ge=0.0, le=1.0)
    lab_reputation: float = Field(0.0, ge=0.0, le=1.0)
    license_quality: float = Field(0.0, ge=0.0, le=1.0)
    
    @property
    def total(self) -> float:
        """Weighted total - actual weights applied in scoring module."""
        # This is just the sum; weighting happens in scoring.py
        return (
            self.size_fit + 
            self.trend_momentum + 
            self.architecture + 
            self.lab_reputation + 
            self.license_quality
        ) / 5


class FilteredModel(BaseModel):
    """
    Model that passed hard filters with heuristic scores attached.
    Ready for LLM enrichment.
    """
    raw: RawModelData
    passed_hard_filters: bool = True
    filter_rejection_reason: Optional[str] = None
    
    heuristic_scores: HeuristicScores = Field(default_factory=HeuristicScores)
    heuristic_score_weighted: float = Field(0.0, ge=0.0, le=1.0)


# ─────────────────────────────────────────────────────────────
# LLM Enrichment Output
# ─────────────────────────────────────────────────────────────

class LLMEnrichment(BaseModel):
    """
    Structured output from LLM enrichment.
    All fields are LLM-generated.
    """
    summary: str = Field(..., description="1-paragraph summary of the model")
    
    use_cases: list[str] = Field(
        default_factory=list,
        description="Primary use cases this model is suited for"
    )
    
    hardware_fit: list[HardwareTier] = Field(
        default_factory=list,
        description="Suggested hardware tiers for inference"
    )
    
    inference_stacks: list[str] = Field(
        default_factory=list,
        description="Compatible inference stacks (vLLM, SGLang, TRT-LLM, etc.)"
    )
    
    benchmark_priority: BenchmarkPriority = Field(
        default=BenchmarkPriority.LOW,
        description="Suggested priority for benchmarking"
    )
    
    confidence: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="LLM's confidence in its assessment"
    )
    
    reasoning: Optional[str] = Field(
        None,
        description="Brief reasoning for the assessment"
    )


# ─────────────────────────────────────────────────────────────
# Enriched Model (after LLM)
# ─────────────────────────────────────────────────────────────

class EnrichedModel(BaseModel):
    """
    Model with LLM enrichment attached.
    Ready for final ranking.
    """
    filtered: FilteredModel
    enrichment: Optional[LLMEnrichment] = None
    enrichment_error: Optional[str] = None
    
    @property
    def is_enriched(self) -> bool:
        return self.enrichment is not None


# ─────────────────────────────────────────────────────────────
# Ranked Model (final output)
# ─────────────────────────────────────────────────────────────

class RankingScores(BaseModel):
    """Breakdown of final ranking components."""
    heuristic_component: float = Field(0.0, ge=0.0, le=1.0)
    llm_confidence_component: float = Field(0.0, ge=0.0, le=1.0)
    hardware_relevance_component: float = Field(0.0, ge=0.0, le=1.0)


class RankedModel(BaseModel):
    """
    Final ranked model with category assignment.
    This is what gets output.
    """
    # Core identification
    model_id: str
    source: DataSource
    author: Optional[str]
    model_name: str
    
    # Key metadata
    parameter_count_b: Optional[float] = Field(None, description="Parameters in billions")
    architecture: Optional[str]
    license: Optional[str]
    downloads: int
    likes: int
    
    # Scores
    heuristic_score: float = Field(..., ge=0.0, le=1.0)
    ranking_scores: RankingScores
    final_score: float = Field(..., ge=0.0, le=1.0)
    
    # Category
    category: ModelCategory
    
    # LLM enrichment (if available)
    summary: Optional[str] = None
    use_cases: list[str] = Field(default_factory=list)
    hardware_fit: list[str] = Field(default_factory=list)
    inference_stacks: list[str] = Field(default_factory=list)
    benchmark_priority: Optional[BenchmarkPriority] = None
    
    # Metadata (timezone-aware UTC)
    discovered_at: datetime = Field(default_factory=_utc_now)
    huggingface_url: Optional[str] = None


# ─────────────────────────────────────────────────────────────
# Pipeline Output
# ─────────────────────────────────────────────────────────────

class PipelineStats(BaseModel):
    """Statistics from a pipeline run."""
    run_date: datetime = Field(default_factory=_utc_now)
    models_fetched: int = 0
    models_after_hard_filter: int = 0
    models_enriched: int = 0
    models_benchmark: int = 0
    models_watch: int = 0
    models_ignore: int = 0
    errors: list[str] = Field(default_factory=list)


class PipelineOutput(BaseModel):
    """Complete output from a pipeline run."""
    stats: PipelineStats
    models: list[RankedModel]
    
    @property
    def benchmark_models(self) -> list[RankedModel]:
        return [m for m in self.models if m.category == ModelCategory.BENCHMARK]
    
    @property
    def watch_models(self) -> list[RankedModel]:
        return [m for m in self.models if m.category == ModelCategory.WATCH]
    
    @property
    def ignore_models(self) -> list[RankedModel]:
        return [m for m in self.models if m.category == ModelCategory.IGNORE]
