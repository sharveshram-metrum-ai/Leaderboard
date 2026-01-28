"""
scoring.py - Soft scoring rules for models that passed hard filters.

Soft scoring assigns a 0-1 score based on multiple weighted factors.
Higher scores indicate more interesting models for benchmarking.
"""

import logging
import math
from typing import Optional

from schemas import FilteredModel, HeuristicScores, RawModelData

logger = logging.getLogger(__name__)


class SoftScorer:
    """
    Computes soft scores for models based on multiple factors.
    
    Scoring factors:
    - Size fit: How well the model size matches our hardware
    - Trend momentum: Recent popularity growth
    - Architecture: Preference for known good architectures
    - Lab reputation: Trust in the model author/organization
    - License quality: Preference for permissive licenses
    """
    
    def __init__(
        self,
        weights: Optional[dict[str, float]] = None,
        trusted_labs: Optional[list[str]] = None,
        preferred_architectures: Optional[list[str]] = None,
        ideal_size_ranges: Optional[list[dict]] = None,
    ):
        # Default weights (should sum to 1.0)
        self.weights = weights or {
            "size_fit": 0.20,
            "trend_momentum": 0.25,
            "architecture": 0.20,
            "lab_reputation": 0.20,
            "license_quality": 0.15,
        }
        
        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
        
        self.trusted_labs = [lab.lower() for lab in (trusted_labs or [])]
        self.preferred_architectures = [arch.lower() for arch in (preferred_architectures or [])]
        
        self.ideal_size_ranges = ideal_size_ranges or [
            {"min": 7, "max": 13, "score": 1.0},
            {"min": 13, "max": 34, "score": 0.9},
            {"min": 34, "max": 72, "score": 0.7},
            {"min": 1, "max": 7, "score": 0.6},
            {"min": 72, "max": 200, "score": 0.4},
        ]
        
        # Permissive licenses get higher scores
        self.license_scores = {
            "apache-2.0": 1.0,
            "mit": 1.0,
            "bsd-3-clause": 0.95,
            "bsd-2-clause": 0.95,
            "cc-by-4.0": 0.9,
            "llama2": 0.8,
            "llama3": 0.8,
            "llama-3": 0.8,
            "gemma": 0.8,
            "openrail": 0.7,
            "cc-by-nc-4.0": 0.5,
            "cc-by-nc-sa-4.0": 0.4,
        }
    
    def score(self, model: RawModelData) -> FilteredModel:
        """
        Compute soft scores for a model.
        
        Returns a FilteredModel with scores attached.
        """
        scores = HeuristicScores(
            size_fit=self._score_size_fit(model),
            trend_momentum=self._score_trend_momentum(model),
            architecture=self._score_architecture(model),
            lab_reputation=self._score_lab_reputation(model),
            license_quality=self._score_license_quality(model),
        )
        
        # Calculate weighted total
        weighted_score = (
            scores.size_fit * self.weights["size_fit"] +
            scores.trend_momentum * self.weights["trend_momentum"] +
            scores.architecture * self.weights["architecture"] +
            scores.lab_reputation * self.weights["lab_reputation"] +
            scores.license_quality * self.weights["license_quality"]
        )
        
        return FilteredModel(
            raw=model,
            passed_hard_filters=True,
            heuristic_scores=scores,
            heuristic_score_weighted=weighted_score,
        )
    
    def _score_size_fit(self, model: RawModelData) -> float:
        """Score based on parameter count fitting our hardware."""
        params_b = model.parameters_billions
        
        if params_b is None:
            # Unknown size gets a neutral score
            return 0.5
        
        # Find matching range
        for range_def in self.ideal_size_ranges:
            if range_def["min"] <= params_b <= range_def["max"]:
                return range_def["score"]
        
        # Outside all ranges - very low score
        return 0.1
    
    def _score_trend_momentum(self, model: RawModelData) -> float:
        """Score based on trending activity."""
        # If we have a pre-computed trending score, use it
        if model.trending_score is not None:
            return min(model.trending_score, 1.0)
        
        # Otherwise compute from downloads/likes
        # Use log scale to handle wide range of values
        downloads = model.downloads or 0
        likes = model.likes or 0
        
        if downloads == 0 and likes == 0:
            return 0.1
        
        # Log-scaled scoring
        # 100 downloads = ~0.3, 10k = ~0.6, 1M = ~0.9
        download_score = min(math.log10(max(downloads, 1)) / 7, 1.0)
        
        # 10 likes = ~0.3, 100 = ~0.5, 1000 = ~0.75
        like_score = min(math.log10(max(likes, 1)) / 4, 1.0)
        
        return 0.6 * download_score + 0.4 * like_score
    
    def _score_architecture(self, model: RawModelData) -> float:
        """Score based on model architecture."""
        if not model.architecture:
            # Unknown architecture - check model ID and tags
            model_lower = model.model_id.lower()
            tags_lower = " ".join(t.lower() for t in model.tags)
            search_text = model_lower + " " + tags_lower
            
            for arch in self.preferred_architectures:
                if arch in search_text:
                    return 1.0
            
            return 0.5  # Unknown architecture
        
        arch_lower = model.architecture.lower()
        
        if arch_lower in self.preferred_architectures:
            return 1.0
        
        # Partial match
        for pref_arch in self.preferred_architectures:
            if pref_arch in arch_lower or arch_lower in pref_arch:
                return 0.8
        
        return 0.4  # Unknown/other architecture
    
    def _score_lab_reputation(self, model: RawModelData) -> float:
        """Score based on the author/organization reputation."""
        if not model.author:
            return 0.3
        
        author_lower = model.author.lower()
        
        # Exact match with trusted lab
        if author_lower in self.trusted_labs:
            return 1.0
        
        # Partial match (e.g., "meta-llama" matches "meta")
        for lab in self.trusted_labs:
            if lab in author_lower or author_lower in lab:
                return 0.9
        
        # Unknown lab - give moderate score
        return 0.4
    
    def _score_license_quality(self, model: RawModelData) -> float:
        """Score based on license permissiveness."""
        if not model.license:
            return 0.3  # Unknown license
        
        license_lower = model.license.lower().replace(" ", "-")
        
        # Exact match
        if license_lower in self.license_scores:
            return self.license_scores[license_lower]
        
        # Partial match
        for license_key, score in self.license_scores.items():
            if license_key in license_lower or license_lower in license_key:
                return score
        
        return 0.3  # Unknown license type
    
    def score_batch(self, models: list[RawModelData]) -> list[FilteredModel]:
        """Score a batch of models."""
        scored = [self.score(model) for model in models]
        
        # Sort by score (highest first)
        scored.sort(key=lambda m: m.heuristic_score_weighted, reverse=True)
        
        logger.info(
            f"Scored {len(scored)} models. "
            f"Top score: {scored[0].heuristic_score_weighted:.3f}, "
            f"Bottom: {scored[-1].heuristic_score_weighted:.3f}"
        )
        
        return scored


def create_scorer(config: dict) -> SoftScorer:
    """Factory function to create a SoftScorer from config."""
    scoring_config = config.get("heuristics", {}).get("scoring", {})
    return SoftScorer(
        weights=scoring_config.get("weights"),
        trusted_labs=scoring_config.get("trusted_labs"),
        preferred_architectures=scoring_config.get("preferred_architectures"),
        ideal_size_ranges=scoring_config.get("ideal_size_ranges"),
    )
