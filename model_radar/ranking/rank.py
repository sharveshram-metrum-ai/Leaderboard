"""
rank.py - Final ranking and categorization of models.

Combines heuristic scores, LLM confidence, and hardware relevance
into a final 0-1 score and assigns categories.
"""

import logging
from typing import Optional

from schemas import (
    BenchmarkPriority,
    EnrichedModel,
    HardwareTier,
    ModelCategory,
    RankedModel,
    RankingScores,
)

logger = logging.getLogger(__name__)


class ModelRanker:
    """
    Computes final ranking scores and assigns categories.
    
    Final score combines:
    - Heuristic score (from soft scoring)
    - LLM confidence (from enrichment)
    - Hardware relevance (fit with target hardware)
    """
    
    def __init__(
        self,
        weights: Optional[dict[str, float]] = None,
        target_hardware: Optional[list[str]] = None,
        benchmark_threshold: float = 0.75,
        watch_threshold: float = 0.50,
    ):
        # Ranking component weights
        self.weights = weights or {
            "heuristic_score": 0.40,
            "llm_confidence": 0.35,
            "hardware_relevance": 0.25,
        }
        
        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
        
        # Hardware we care about
        self.target_hardware = [
            HardwareTier(hw) for hw in (target_hardware or ["RTX6000", "H200", "B200"])
        ]
        
        # Category thresholds
        self.benchmark_threshold = benchmark_threshold
        self.watch_threshold = watch_threshold
    
    def rank(self, model: EnrichedModel) -> RankedModel:
        """
        Compute final ranking for a single model.
        """
        # Calculate component scores
        heuristic_component = model.filtered.heuristic_score_weighted
        
        llm_confidence_component = self._compute_llm_confidence(model)
        hardware_relevance_component = self._compute_hardware_relevance(model)
        
        # Compute final weighted score
        final_score = (
            heuristic_component * self.weights["heuristic_score"] +
            llm_confidence_component * self.weights["llm_confidence"] +
            hardware_relevance_component * self.weights["hardware_relevance"]
        )
        
        # Determine category
        category = self._categorize(final_score, model)
        
        # Build ranked model
        raw = model.filtered.raw
        enrichment = model.enrichment
        
        return RankedModel(
            model_id=raw.model_id,
            source=raw.source,
            author=raw.author,
            model_name=raw.model_name,
            parameter_count_b=raw.parameters_billions,
            architecture=raw.architecture,
            license=raw.license,
            downloads=raw.downloads,
            likes=raw.likes,
            heuristic_score=heuristic_component,
            ranking_scores=RankingScores(
                heuristic_component=heuristic_component,
                llm_confidence_component=llm_confidence_component,
                hardware_relevance_component=hardware_relevance_component,
            ),
            final_score=final_score,
            category=category,
            summary=enrichment.summary if enrichment else None,
            use_cases=enrichment.use_cases if enrichment else [],
            hardware_fit=[hw.value for hw in enrichment.hardware_fit] if enrichment else [],
            inference_stacks=enrichment.inference_stacks if enrichment else [],
            benchmark_priority=enrichment.benchmark_priority if enrichment else None,
            huggingface_url=f"https://huggingface.co/{raw.model_id}" if raw.source.value == "huggingface" else None,
        )
    
    def _compute_llm_confidence(self, model: EnrichedModel) -> float:
        """
        Compute LLM confidence component.
        
        If no enrichment, returns neutral score (0.5).
        """
        if not model.enrichment:
            return 0.5
        
        # Base confidence from LLM
        confidence = model.enrichment.confidence
        
        # Boost for high benchmark priority
        if model.enrichment.benchmark_priority == BenchmarkPriority.HIGH:
            confidence = min(confidence + 0.1, 1.0)
        elif model.enrichment.benchmark_priority == BenchmarkPriority.LOW:
            confidence = max(confidence - 0.1, 0.0)
        
        return confidence
    
    def _compute_hardware_relevance(self, model: EnrichedModel) -> float:
        """
        Compute hardware relevance score.
        
        Higher score if model fits our target hardware.
        """
        # If we have LLM hardware fit data, use it
        if model.enrichment and model.enrichment.hardware_fit:
            matches = sum(
                1 for hw in model.enrichment.hardware_fit 
                if hw in self.target_hardware
            )
            if matches > 0:
                return min(0.5 + (matches * 0.2), 1.0)
        
        # Otherwise infer from parameter count
        params_b = model.filtered.raw.parameters_billions
        
        if params_b is None:
            return 0.5  # Unknown size
        
        # Map parameter count to hardware fit
        # RTX6000 (24GB): ~13B or less
        # H200 (80GB): ~72B or less
        # B200 (192GB): larger models
        
        if params_b <= 13:
            return 1.0  # Fits RTX6000
        elif params_b <= 72:
            return 0.8  # Fits H200
        elif params_b <= 200:
            return 0.6  # Fits B200
        else:
            return 0.3  # Too large for our hardware
    
    def _categorize(self, score: float, model: EnrichedModel) -> ModelCategory:
        """
        Assign category based on score and other factors.
        """
        # High priority from LLM can boost category
        if model.enrichment:
            if model.enrichment.benchmark_priority == BenchmarkPriority.HIGH:
                # Lower threshold for high-priority models
                if score >= self.benchmark_threshold - 0.1:
                    return ModelCategory.BENCHMARK
        
        # Standard thresholds
        if score >= self.benchmark_threshold:
            return ModelCategory.BENCHMARK
        elif score >= self.watch_threshold:
            return ModelCategory.WATCH
        else:
            return ModelCategory.IGNORE
    
    def rank_batch(self, models: list[EnrichedModel]) -> list[RankedModel]:
        """
        Rank a batch of models and sort by final score.
        """
        ranked = [self.rank(m) for m in models]
        
        # Sort by final score (highest first)
        ranked.sort(key=lambda m: m.final_score, reverse=True)
        
        # Log summary
        benchmark_count = sum(1 for m in ranked if m.category == ModelCategory.BENCHMARK)
        watch_count = sum(1 for m in ranked if m.category == ModelCategory.WATCH)
        ignore_count = sum(1 for m in ranked if m.category == ModelCategory.IGNORE)
        
        logger.info(
            f"Ranked {len(ranked)} models: "
            f"{benchmark_count} benchmark, {watch_count} watch, {ignore_count} ignore"
        )
        
        return ranked


def create_ranker(config: dict) -> ModelRanker:
    """Factory function to create a ModelRanker from config."""
    ranking_config = config.get("ranking", {})
    thresholds = ranking_config.get("thresholds", {})
    
    return ModelRanker(
        weights=ranking_config.get("weights"),
        target_hardware=ranking_config.get("target_hardware"),
        benchmark_threshold=thresholds.get("benchmark", 0.75),
        watch_threshold=thresholds.get("watch", 0.50),
    )
