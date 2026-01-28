"""
test_filters.py - Tests for hard filtering logic.

Run with: python -m pytest tests/
"""

import pytest

# Add parent directory to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from schemas import DataSource, RawModelData
from heuristics.filters import HardFilter, FilterResult


class TestHardFilter:
    """Tests for HardFilter class."""
    
    @pytest.fixture
    def default_filter(self):
        """Create a filter with default settings."""
        return HardFilter(
            min_downloads=100,
            min_parameters_b=0.1,
            max_parameters_b=200,
            blocked_licenses=["other", "unknown"],
            allowed_task_types=["text-generation", "conversational"],
            blocked_keywords=["gguf", "gptq", "awq"],
        )
    
    @pytest.fixture
    def passing_model(self):
        """Create a model that should pass all filters."""
        return RawModelData(
            model_id="meta-llama/Llama-2-7b",
            source=DataSource.HUGGINGFACE,
            model_name="Llama-2-7b",
            downloads=50000,
            parameter_count=7_000_000_000,
            license="llama2",
            pipeline_tag="text-generation",
            tags=["llama", "text-generation"],
        )
    
    def test_passing_model(self, default_filter, passing_model):
        """Test that a valid model passes all filters."""
        result = default_filter.apply(passing_model)
        assert result.passed is True
        assert result.rejection_reason is None
    
    def test_filter_low_downloads(self, default_filter):
        """Test filtering models with too few downloads."""
        model = RawModelData(
            model_id="test/low-downloads",
            source=DataSource.HUGGINGFACE,
            model_name="low-downloads",
            downloads=10,  # Below threshold
        )
        result = default_filter.apply(model)
        assert result.passed is False
        assert "Downloads" in result.rejection_reason
    
    def test_filter_too_small(self, default_filter):
        """Test filtering models that are too small."""
        model = RawModelData(
            model_id="test/tiny",
            source=DataSource.HUGGINGFACE,
            model_name="tiny",
            downloads=1000,
            parameter_count=10_000_000,  # 10M - below 0.1B threshold
        )
        result = default_filter.apply(model)
        assert result.passed is False
        assert "below minimum" in result.rejection_reason
    
    def test_filter_too_large(self, default_filter):
        """Test filtering models that are too large."""
        model = RawModelData(
            model_id="test/huge",
            source=DataSource.HUGGINGFACE,
            model_name="huge",
            downloads=1000,
            parameter_count=500_000_000_000,  # 500B - above 200B threshold
        )
        result = default_filter.apply(model)
        assert result.passed is False
        assert "above maximum" in result.rejection_reason
    
    def test_filter_blocked_license(self, default_filter):
        """Test filtering models with blocked licenses."""
        model = RawModelData(
            model_id="test/bad-license",
            source=DataSource.HUGGINGFACE,
            model_name="bad-license",
            downloads=1000,
            license="other",
        )
        result = default_filter.apply(model)
        assert result.passed is False
        assert "license" in result.rejection_reason.lower()
    
    def test_filter_wrong_task(self, default_filter):
        """Test filtering models with wrong task type."""
        model = RawModelData(
            model_id="test/image-model",
            source=DataSource.HUGGINGFACE,
            model_name="image-model",
            downloads=1000,
            pipeline_tag="image-classification",
        )
        result = default_filter.apply(model)
        assert result.passed is False
        assert "Task type" in result.rejection_reason
    
    def test_filter_blocked_keyword(self, default_filter):
        """Test filtering models with blocked keywords."""
        model = RawModelData(
            model_id="test/model-gguf",
            source=DataSource.HUGGINGFACE,
            model_name="model-gguf",
            downloads=1000,
            tags=["llama", "gguf"],  # Contains blocked keyword
        )
        result = default_filter.apply(model)
        assert result.passed is False
        assert "blocked keyword" in result.rejection_reason.lower()
    
    def test_unknown_params_passes(self, default_filter):
        """Test that unknown parameter count doesn't reject."""
        model = RawModelData(
            model_id="test/unknown-size",
            source=DataSource.HUGGINGFACE,
            model_name="unknown-size",
            downloads=1000,
            parameter_count=None,  # Unknown
            pipeline_tag="text-generation",
        )
        result = default_filter.apply(model)
        assert result.passed is True
    
    def test_batch_filter(self, default_filter, passing_model):
        """Test batch filtering."""
        failing_model = RawModelData(
            model_id="test/failing",
            source=DataSource.HUGGINGFACE,
            model_name="failing",
            downloads=5,  # Too low
        )
        
        passed, rejected = default_filter.filter_batch([passing_model, failing_model])
        
        assert len(passed) == 1
        assert len(rejected) == 1
        assert passed[0].model_id == passing_model.model_id


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
