"""
test_schemas.py - Tests for Pydantic schemas.

Run with: python -m pytest tests/
"""

import pytest
from datetime import datetime

# Add parent directory to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from schemas import (
    DataSource,
    RawModelData,
    FilteredModel,
    HeuristicScores,
    EnrichedModel,
    LLMEnrichment,
    RankedModel,
    RankingScores,
    ModelCategory,
    BenchmarkPriority,
    HardwareTier,
    PipelineOutput,
    PipelineStats,
)


class TestRawModelData:
    """Tests for RawModelData schema."""
    
    def test_basic_creation(self):
        """Test creating a basic RawModelData instance."""
        model = RawModelData(
            model_id="meta-llama/Llama-2-7b",
            source=DataSource.HUGGINGFACE,
            model_name="Llama-2-7b",
        )
        assert model.model_id == "meta-llama/Llama-2-7b"
        assert model.source == DataSource.HUGGINGFACE
        assert model.downloads == 0
        assert model.likes == 0
    
    def test_parameters_billions_property(self):
        """Test the parameters_billions computed property."""
        model = RawModelData(
            model_id="test/model",
            source=DataSource.HUGGINGFACE,
            model_name="model",
            parameter_count=7_000_000_000,
        )
        assert model.parameters_billions == 7.0
    
    def test_parameters_billions_none(self):
        """Test parameters_billions when count is None."""
        model = RawModelData(
            model_id="test/model",
            source=DataSource.HUGGINGFACE,
            model_name="model",
        )
        assert model.parameters_billions is None


class TestHeuristicScores:
    """Tests for HeuristicScores schema."""
    
    def test_default_scores(self):
        """Test default score values."""
        scores = HeuristicScores()
        assert scores.size_fit == 0.0
        assert scores.trend_momentum == 0.0
        assert scores.total == 0.0
    
    def test_total_calculation(self):
        """Test the total score calculation."""
        scores = HeuristicScores(
            size_fit=1.0,
            trend_momentum=0.5,
            architecture=0.8,
            lab_reputation=0.9,
            license_quality=0.7,
        )
        # Total is average of all scores
        expected = (1.0 + 0.5 + 0.8 + 0.9 + 0.7) / 5
        assert abs(scores.total - expected) < 0.001


class TestFilteredModel:
    """Tests for FilteredModel schema."""
    
    def test_creation_with_raw(self):
        """Test creating FilteredModel with RawModelData."""
        raw = RawModelData(
            model_id="test/model",
            source=DataSource.HUGGINGFACE,
            model_name="model",
        )
        filtered = FilteredModel(raw=raw)
        assert filtered.passed_hard_filters is True
        assert filtered.heuristic_score_weighted == 0.0


class TestLLMEnrichment:
    """Tests for LLMEnrichment schema."""
    
    def test_basic_enrichment(self):
        """Test creating basic LLM enrichment."""
        enrichment = LLMEnrichment(
            summary="A test model for unit testing.",
            use_cases=["testing", "development"],
            hardware_fit=[HardwareTier.RTX6000],
            benchmark_priority=BenchmarkPriority.MEDIUM,
            confidence=0.8,
        )
        assert enrichment.summary == "A test model for unit testing."
        assert len(enrichment.use_cases) == 2
        assert enrichment.confidence == 0.8


class TestRankedModel:
    """Tests for RankedModel schema."""
    
    def test_full_ranked_model(self):
        """Test creating a fully populated RankedModel."""
        model = RankedModel(
            model_id="meta-llama/Llama-2-7b",
            source=DataSource.HUGGINGFACE,
            author="meta-llama",
            model_name="Llama-2-7b",
            parameter_count_b=7.0,
            architecture="llama",
            license="llama2",
            downloads=1000000,
            likes=5000,
            heuristic_score=0.85,
            ranking_scores=RankingScores(
                heuristic_component=0.85,
                llm_confidence_component=0.9,
                hardware_relevance_component=0.8,
            ),
            final_score=0.85,
            category=ModelCategory.BENCHMARK,
        )
        assert model.category == ModelCategory.BENCHMARK
        assert model.final_score == 0.85


class TestPipelineOutput:
    """Tests for PipelineOutput schema."""
    
    def test_category_properties(self):
        """Test the category filter properties."""
        benchmark_model = RankedModel(
            model_id="test/benchmark",
            source=DataSource.HUGGINGFACE,
            author="test",
            model_name="benchmark",
            downloads=1000,
            likes=100,
            heuristic_score=0.9,
            ranking_scores=RankingScores(),
            final_score=0.9,
            category=ModelCategory.BENCHMARK,
        )
        
        watch_model = RankedModel(
            model_id="test/watch",
            source=DataSource.HUGGINGFACE,
            author="test",
            model_name="watch",
            downloads=500,
            likes=50,
            heuristic_score=0.6,
            ranking_scores=RankingScores(),
            final_score=0.6,
            category=ModelCategory.WATCH,
        )
        
        output = PipelineOutput(
            stats=PipelineStats(),
            models=[benchmark_model, watch_model],
        )
        
        assert len(output.benchmark_models) == 1
        assert len(output.watch_models) == 1
        assert len(output.ignore_models) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
