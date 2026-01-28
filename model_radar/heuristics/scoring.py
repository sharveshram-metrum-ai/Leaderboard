"""
scoring.py - Soft scoring rules for models that passed hard filters.

Soft scoring assigns a 0-1 score based on multiple weighted factors.
Higher scores indicate more interesting models for benchmarking.

Key scoring considerations:
- Novelty bonus: New architectures, MoE models, large capability jumps
- Redundancy penalty: Incremental finetunes of well-known baselines
- Size-based adjustments: Prefer significant models over small incremental releases
"""

import logging
import math
import re
from typing import Optional

from schemas import FilteredModel, HeuristicScores, RawModelData

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# Known Baseline Patterns for Redundancy Detection
# ─────────────────────────────────────────────────────────────

# Well-known model families where incremental finetunes are common.
# Pattern format: (regex_pattern, base_name_for_logging)
# These models are valuable but over-represented - minor variants get penalized.
KNOWN_BASELINE_PATTERNS = [
    (r"llama[-_]?3\.?1?", "llama-3"),
    (r"llama[-_]?2", "llama-2"),
    (r"mistral[-_]?v?0?\.?[123]?", "mistral"),
    (r"mixtral", "mixtral"),
    (r"qwen[-_]?2\.?5?", "qwen2"),
    (r"qwen[-_]?1\.?5?", "qwen1.5"),
    (r"phi[-_]?[34]", "phi"),
    (r"gemma[-_]?[12]?", "gemma"),
]

# Indicators that a model is a finetune/variant rather than a new base model
FINETUNE_INDICATORS = [
    "instruct", "chat", "dpo", "rlhf", "sft", "aligned",
    "uncensored", "abliterated", "gguf", "gptq", "awq", "exl2",
    "fp16", "bf16", "int8", "int4", "quantized",
]

# Indicators of genuine novelty that should boost scores
NOVELTY_INDICATORS = [
    "moe", "mixture-of-experts", "sparse",  # MoE architectures
    "mamba", "rwkv", "ssm", "state-space",  # Novel architectures
    "multimodal", "vision", "vlm",  # Multimodal capabilities
    "long-context", "128k", "256k", "1m",  # Long context innovations
]


def _is_known_baseline_variant(model_id: str, tags: list[str]) -> tuple[bool, Optional[str]]:
    """
    Check if a model is an incremental variant of a known baseline.
    
    Returns (is_variant, baseline_name) tuple.
    Variants are finetunes, quantizations, or minor modifications of
    well-established model families (Llama-3, Mixtral, Qwen2, etc.).
    """
    search_text = model_id.lower() + " " + " ".join(t.lower() for t in tags)
    
    for pattern, base_name in KNOWN_BASELINE_PATTERNS:
        if re.search(pattern, search_text):
            # Check for finetune indicators to confirm it's a variant
            for indicator in FINETUNE_INDICATORS:
                if indicator in search_text:
                    return True, base_name
            # Even without finetune indicators, if it matches a known pattern
            # and isn't from the original author, it's likely a variant
            return True, base_name
    
    return False, None


def _has_novelty_indicators(model_id: str, tags: list[str], architecture: Optional[str]) -> bool:
    """
    Check if model shows signs of genuine novelty.
    
    Novelty indicators include: MoE architecture, new architecture types,
    multimodal capabilities, or significant context length improvements.
    """
    search_text = model_id.lower() + " " + " ".join(t.lower() for t in tags)
    if architecture:
        search_text += " " + architecture.lower()
    
    for indicator in NOVELTY_INDICATORS:
        if indicator in search_text:
            return True
    
    return False


def _is_moe_model(model_id: str, tags: list[str], architecture: Optional[str]) -> bool:
    """Check if model is a Mixture-of-Experts architecture."""
    search_text = model_id.lower() + " " + " ".join(t.lower() for t in tags)
    if architecture:
        search_text += " " + architecture.lower()
    
    return any(ind in search_text for ind in ["moe", "mixtral", "mixture", "sparse"])


class SoftScorer:
    """
    Computes soft scores for models based on multiple factors.
    
    Scoring factors:
    - Size fit: How well the model size matches our hardware
    - Trend momentum: Recent popularity growth
    - Architecture: Preference for known good architectures
    - Lab reputation: Trust in the model author/organization
    - License quality: Preference for permissive licenses
    
    Post-scoring adjustments:
    - Novelty bonus: Boost for MoE, new architectures, large models (>=30B)
    - Redundancy penalty: Reduce score for incremental finetunes of known baselines
    """
    
    # Penalty applied to incremental variants of known baselines (e.g., llama-3.1 finetunes)
    # This reduces benchmark priority but doesn't fully discard models
    BASELINE_VARIANT_PENALTY = 0.12
    
    # Bonus for models showing genuine novelty (MoE, new architectures)
    NOVELTY_BONUS = 0.08
    
    # Bonus for large capability jumps (>=30B parameters)
    LARGE_MODEL_BONUS = 0.05
    
    # Penalty for small incremental releases (<10B) without novelty
    SMALL_INCREMENTAL_PENALTY = 0.06
    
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
        
        Applies post-hoc adjustments:
        - Novelty bonus for MoE, new architectures, large models
        - Redundancy penalty for incremental variants of known baselines
        - Small model penalty for <10B incremental releases
        """
        scores = HeuristicScores(
            size_fit=self._score_size_fit(model),
            trend_momentum=self._score_trend_momentum(model),
            architecture=self._score_architecture(model),
            lab_reputation=self._score_lab_reputation(model),
            license_quality=self._score_license_quality(model),
        )
        
        # Calculate base weighted total
        weighted_score = (
            scores.size_fit * self.weights["size_fit"] +
            scores.trend_momentum * self.weights["trend_momentum"] +
            scores.architecture * self.weights["architecture"] +
            scores.lab_reputation * self.weights["lab_reputation"] +
            scores.license_quality * self.weights["license_quality"]
        )
        
        # Apply novelty/redundancy adjustments
        weighted_score = self._apply_novelty_adjustments(model, weighted_score)
        
        return FilteredModel(
            raw=model,
            passed_hard_filters=True,
            heuristic_scores=scores,
            heuristic_score_weighted=weighted_score,
        )
    
    def _apply_novelty_adjustments(self, model: RawModelData, base_score: float) -> float:
        """
        Apply novelty bonuses and redundancy penalties to the base score.
        
        This improves benchmark selection quality by:
        - Boosting genuinely novel models (MoE, new architectures, large capability jumps)
        - Penalizing incremental finetunes of well-known baselines
        - Penalizing small (<10B) incremental releases without novelty
        
        Adjustments are capped to keep final score in [0, 1] range.
        """
        adjusted_score = base_score
        params_b = model.parameters_billions
        
        # Check for novelty indicators
        has_novelty = _has_novelty_indicators(model.model_id, model.tags, model.architecture)
        is_moe = _is_moe_model(model.model_id, model.tags, model.architecture)
        is_variant, baseline_name = _is_known_baseline_variant(model.model_id, model.tags)
        
        # BONUS: MoE or novel architecture
        if is_moe or has_novelty:
            adjusted_score += self.NOVELTY_BONUS
            logger.debug(f"{model.model_id}: +{self.NOVELTY_BONUS:.2f} novelty bonus")
        
        # BONUS: Large capability jump (>=30B) - represents meaningful scale
        if params_b is not None and params_b >= 30:
            adjusted_score += self.LARGE_MODEL_BONUS
            logger.debug(f"{model.model_id}: +{self.LARGE_MODEL_BONUS:.2f} large model bonus")
        
        # PENALTY: Incremental variant of known baseline (unless novel)
        if is_variant and not has_novelty:
            adjusted_score -= self.BASELINE_VARIANT_PENALTY
            logger.debug(
                f"{model.model_id}: -{self.BASELINE_VARIANT_PENALTY:.2f} "
                f"baseline variant penalty ({baseline_name})"
            )
        
        # PENALTY: Small (<10B) incremental release without novelty
        # These are common finetunes that add little benchmark value
        if params_b is not None and params_b < 10 and is_variant and not has_novelty:
            adjusted_score -= self.SMALL_INCREMENTAL_PENALTY
            logger.debug(
                f"{model.model_id}: -{self.SMALL_INCREMENTAL_PENALTY:.2f} "
                f"small incremental penalty"
            )
        
        # Clamp to valid range [0, 1]
        return max(0.0, min(1.0, adjusted_score))
    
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
