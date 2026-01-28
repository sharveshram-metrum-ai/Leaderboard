"""
filters.py - Hard filters to reject models that don't meet basic criteria.

Hard filters are pass/fail gates. Models that fail any hard filter
are immediately dropped from the pipeline.
"""

import logging
import re
from dataclasses import dataclass
from typing import Optional

from schemas import RawModelData

logger = logging.getLogger(__name__)


@dataclass
class FilterResult:
    """Result of applying hard filters to a model."""
    passed: bool
    rejection_reason: Optional[str] = None


class HardFilter:
    """
    Applies hard filters to reject models that don't meet criteria.
    
    Filters:
    - Parameter count bounds
    - License restrictions
    - Task type requirements
    - Keyword blocklist
    """
    
    def __init__(
        self,
        min_downloads: int = 100,
        min_parameters_b: float = 0.1,
        max_parameters_b: float = 200,
        blocked_licenses: Optional[list[str]] = None,
        allowed_task_types: Optional[list[str]] = None,
        blocked_keywords: Optional[list[str]] = None,
    ):
        self.min_downloads = min_downloads
        self.min_parameters_b = min_parameters_b
        self.max_parameters_b = max_parameters_b
        self.blocked_licenses = [l.lower() for l in (blocked_licenses or [])]
        self.allowed_task_types = [t.lower() for t in (allowed_task_types or [])]
        self.blocked_keywords = [k.lower() for k in (blocked_keywords or [])]
        
        # Compile keyword patterns for efficiency
        self._blocked_patterns = [
            re.compile(re.escape(kw), re.IGNORECASE) 
            for kw in self.blocked_keywords
        ]
    
    def apply(self, model: RawModelData) -> FilterResult:
        """
        Apply all hard filters to a model.
        
        Returns FilterResult indicating pass/fail and reason.
        """
        # Check downloads
        if model.downloads < self.min_downloads:
            return FilterResult(
                passed=False,
                rejection_reason=f"Downloads ({model.downloads}) below minimum ({self.min_downloads})"
            )
        
        # Check parameter count
        param_check = self._check_parameters(model)
        if not param_check.passed:
            return param_check
        
        # Check license
        license_check = self._check_license(model)
        if not license_check.passed:
            return license_check
        
        # Check task type
        task_check = self._check_task_type(model)
        if not task_check.passed:
            return task_check
        
        # Check blocked keywords
        keyword_check = self._check_blocked_keywords(model)
        if not keyword_check.passed:
            return keyword_check
        
        return FilterResult(passed=True)
    
    def _check_parameters(self, model: RawModelData) -> FilterResult:
        """Check if parameter count is within bounds."""
        params_b = model.parameters_billions
        
        # If we can't determine parameter count, let it through
        # (will be scored lower by soft scoring)
        if params_b is None:
            logger.debug(f"Model {model.model_id}: Unknown parameter count, passing filter")
            return FilterResult(passed=True)
        
        if params_b < self.min_parameters_b:
            return FilterResult(
                passed=False,
                rejection_reason=f"Parameters ({params_b:.1f}B) below minimum ({self.min_parameters_b}B)"
            )
        
        if params_b > self.max_parameters_b:
            return FilterResult(
                passed=False,
                rejection_reason=f"Parameters ({params_b:.1f}B) above maximum ({self.max_parameters_b}B)"
            )
        
        return FilterResult(passed=True)
    
    def _check_license(self, model: RawModelData) -> FilterResult:
        """Check if license is acceptable."""
        if not self.blocked_licenses:
            return FilterResult(passed=True)
        
        if not model.license:
            # Unknown license - let it through but note it
            logger.debug(f"Model {model.model_id}: Unknown license")
            return FilterResult(passed=True)
        
        license_lower = model.license.lower()
        
        for blocked in self.blocked_licenses:
            if blocked in license_lower or license_lower == blocked:
                return FilterResult(
                    passed=False,
                    rejection_reason=f"Blocked license: {model.license}"
                )
        
        return FilterResult(passed=True)
    
    def _check_task_type(self, model: RawModelData) -> FilterResult:
        """Check if task type is allowed."""
        if not self.allowed_task_types:
            return FilterResult(passed=True)
        
        if not model.pipeline_tag:
            # Unknown task type - let it through
            return FilterResult(passed=True)
        
        task_lower = model.pipeline_tag.lower()
        
        if task_lower not in self.allowed_task_types:
            return FilterResult(
                passed=False,
                rejection_reason=f"Task type '{model.pipeline_tag}' not in allowed list"
            )
        
        return FilterResult(passed=True)
    
    def _check_blocked_keywords(self, model: RawModelData) -> FilterResult:
        """Check for blocked keywords in model ID and tags."""
        if not self.blocked_keywords:
            return FilterResult(passed=True)
        
        # Build searchable text
        searchable = model.model_id.lower()
        if model.tags:
            searchable += " " + " ".join(t.lower() for t in model.tags)
        
        for pattern in self._blocked_patterns:
            if pattern.search(searchable):
                return FilterResult(
                    passed=False,
                    rejection_reason=f"Contains blocked keyword: {pattern.pattern}"
                )
        
        return FilterResult(passed=True)
    
    def filter_batch(self, models: list[RawModelData]) -> tuple[list[RawModelData], list[tuple[RawModelData, str]]]:
        """
        Apply filters to a batch of models.
        
        Returns:
            - List of models that passed
            - List of (model, reason) tuples for rejected models
        """
        passed = []
        rejected = []
        
        for model in models:
            result = self.apply(model)
            if result.passed:
                passed.append(model)
            else:
                rejected.append((model, result.rejection_reason or "Unknown reason"))
        
        logger.info(
            f"Hard filter results: {len(passed)} passed, {len(rejected)} rejected "
            f"(of {len(models)} total)"
        )
        
        return passed, rejected


def create_filter(config: dict) -> HardFilter:
    """Factory function to create a HardFilter from config."""
    hf_config = config.get("heuristics", {}).get("hard_filters", {})
    return HardFilter(
        min_downloads=hf_config.get("min_downloads", 100),
        min_parameters_b=hf_config.get("min_parameters_b", 0.1),
        max_parameters_b=hf_config.get("max_parameters_b", 200),
        blocked_licenses=hf_config.get("blocked_licenses"),
        allowed_task_types=hf_config.get("allowed_task_types"),
        blocked_keywords=hf_config.get("blocked_keywords"),
    )
