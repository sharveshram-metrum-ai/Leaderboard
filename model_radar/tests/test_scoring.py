"""
test_scoring.py - Tests for soft scoring logic.

Run with: python -m pytest tests/
"""

import pytest

# Add parent directory to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from schemas import DataSource, RawModelData
from heuristics.scoring import SoftScorer


class TestSoftScorer:
    """Tests for SoftScorer class."""
    
    @pytest.fixture
    def scorer(self):
        """Create a scorer with test configuration."""
        return SoftScorer(
            trusted_labs=["meta-llama", "mistralai", "google"],
            preferred_architectures=["llama", "mistral", "qwen"],
            ideal_size_ranges=[
                {"min": 7, "max": 13, "score": 1.0},
                {"min": 1, "max": 7, "score": 0.6},
                {"min": 13, "max": 70, "score": 0.7},
            ],
        )
    
    def test_score_trusted_lab(self, scorer):
        """Test that trusted labs get high reputation score."""
        model = RawModelData(
            model_id="meta-llama/Llama-2-7b",
            source=DataSource.HUGGINGFACE,
            author="meta-llama",
            model_name="Llama-2-7b",
            downloads=100000,
            likes=5000,
        )
        
        filtered = scorer.score(model)
        assert filtered.heuristic_scores.lab_reputation == 1.0
    
    def test_score_unknown_lab(self, scorer):
        """Test that unknown labs get moderate reputation score."""
        model = RawModelData(
            model_id="random-user/some-model",
            source=DataSource.HUGGINGFACE,
            author="random-user",
            model_name="some-model",
            downloads=1000,
            likes=50,
        )
        
        filtered = scorer.score(model)
        assert filtered.heuristic_scores.lab_reputation < 0.5
    
    def test_score_ideal_size(self, scorer):
        """Test that ideal size range gets high score."""
        model = RawModelData(
            model_id="test/7b-model",
            source=DataSource.HUGGINGFACE,
            model_name="7b-model",
            parameter_count=7_000_000_000,  # 7B - in ideal range
        )
        
        filtered = scorer.score(model)
        assert filtered.heuristic_scores.size_fit == 1.0
    
    def test_score_small_size(self, scorer):
        """Test that smaller models get lower size score."""
        model = RawModelData(
            model_id="test/1b-model",
            source=DataSource.HUGGINGFACE,
            model_name="1b-model",
            parameter_count=1_000_000_000,  # 1B
        )
        
        filtered = scorer.score(model)
        assert filtered.heuristic_scores.size_fit == 0.6
    
    def test_score_unknown_size(self, scorer):
        """Test that unknown size gets neutral score."""
        model = RawModelData(
            model_id="test/unknown-size",
            source=DataSource.HUGGINGFACE,
            model_name="unknown-size",
            parameter_count=None,
        )
        
        filtered = scorer.score(model)
        assert filtered.heuristic_scores.size_fit == 0.5
    
    def test_score_preferred_architecture(self, scorer):
        """Test that preferred architectures get high score."""
        model = RawModelData(
            model_id="test/llama-model",
            source=DataSource.HUGGINGFACE,
            model_name="llama-model",
            architecture="llama",
        )
        
        filtered = scorer.score(model)
        assert filtered.heuristic_scores.architecture == 1.0
    
    def test_score_trending(self, scorer):
        """Test trending score with high downloads/likes."""
        model = RawModelData(
            model_id="test/trending",
            source=DataSource.HUGGINGFACE,
            model_name="trending",
            downloads=1_000_000,
            likes=10_000,
        )
        
        filtered = scorer.score(model)
        assert filtered.heuristic_scores.trend_momentum > 0.7
    
    def test_score_not_trending(self, scorer):
        """Test trending score with low downloads/likes."""
        model = RawModelData(
            model_id="test/obscure",
            source=DataSource.HUGGINGFACE,
            model_name="obscure",
            downloads=100,
            likes=5,
        )
        
        filtered = scorer.score(model)
        assert filtered.heuristic_scores.trend_momentum < 0.5
    
    def test_weighted_score_calculation(self, scorer):
        """Test that weighted score is properly calculated."""
        model = RawModelData(
            model_id="meta-llama/Llama-2-7b",
            source=DataSource.HUGGINGFACE,
            author="meta-llama",
            model_name="Llama-2-7b",
            parameter_count=7_000_000_000,
            architecture="llama",
            license="apache-2.0",
            downloads=1_000_000,
            likes=10_000,
        )
        
        filtered = scorer.score(model)
        
        # Weighted score should be between 0 and 1
        assert 0 <= filtered.heuristic_score_weighted <= 1
        
        # This model should score very high
        assert filtered.heuristic_score_weighted > 0.7
    
    def test_batch_scoring_sorted(self, scorer):
        """Test that batch scoring returns sorted results."""
        models = [
            RawModelData(
                model_id="test/low",
                source=DataSource.HUGGINGFACE,
                model_name="low",
                downloads=100,
            ),
            RawModelData(
                model_id="meta-llama/high",
                source=DataSource.HUGGINGFACE,
                author="meta-llama",
                model_name="high",
                downloads=1_000_000,
                architecture="llama",
            ),
        ]
        
        scored = scorer.score_batch(models)
        
        # Should be sorted highest first
        assert scored[0].heuristic_score_weighted >= scored[1].heuristic_score_weighted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
