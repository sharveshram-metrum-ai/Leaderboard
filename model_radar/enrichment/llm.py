"""
llm.py - LLM-based enrichment for high-signal models.

Uses an OpenRouter-compatible API to generate structured
assessments of models including:
- Summary
- Use cases
- Hardware fit
- Inference stack compatibility
- Benchmark priority
"""

import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Optional

import httpx

from schemas import (
    BenchmarkPriority,
    EnrichedModel,
    FilteredModel,
    HardwareTier,
    LLMEnrichment,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# LLM Client Interface
# ─────────────────────────────────────────────────────────────

class LLMClient(ABC):
    """Abstract interface for LLM clients."""
    
    @abstractmethod
    def complete(self, prompt: str, system: str = "") -> str:
        """Generate a completion for the given prompt."""
        pass


class OpenRouterClient(LLMClient):
    """
    OpenRouter-compatible LLM client.
    
    Works with OpenRouter, OpenAI, or any compatible API.
    """
    
    def __init__(
        self,
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "anthropic/claude-3-haiku",
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client: Optional[httpx.Client] = None
    
    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=60.0)
        return self._client
    
    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None
    
    def complete(self, prompt: str, system: str = "") -> str:
        """Generate a completion using the OpenRouter API."""
        if not self.api_key:
            raise ValueError(
                "No API key provided. Set OPENROUTER_API_KEY environment variable "
                "or pass api_key to constructor."
            )
        
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
            },
        )
        response.raise_for_status()
        
        data = response.json()
        return data["choices"][0]["message"]["content"]


class MockLLMClient(LLMClient):
    """
    Mock LLM client for testing without API calls.
    
    Generates deterministic responses based on model metadata.
    """
    
    def complete(self, prompt: str, system: str = "") -> str:
        """Generate a mock response."""
        # Return a valid JSON structure
        return json.dumps({
            "summary": "This is a mock summary for testing purposes.",
            "use_cases": ["general text generation", "chat"],
            "hardware_fit": ["RTX6000"],
            "inference_stacks": ["vLLM"],
            "benchmark_priority": "medium",
            "confidence": 0.5,
            "reasoning": "Mock assessment - no actual LLM call made."
        })


# ─────────────────────────────────────────────────────────────
# Enrichment Logic
# ─────────────────────────────────────────────────────────────

ENRICHMENT_SYSTEM_PROMPT = """You are an AI model evaluation expert. Your task is to assess 
machine learning models and provide structured analysis.

You MUST respond with valid JSON only. No markdown, no explanation outside the JSON.

The JSON schema you must follow:
{
  "summary": "1-paragraph summary of the model",
  "use_cases": ["list", "of", "use", "cases"],
  "hardware_fit": ["RTX6000", "H200", "B200"],
  "inference_stacks": ["vLLM", "SGLang", "TRT-LLM"],
  "benchmark_priority": "high" | "medium" | "low",
  "confidence": 0.0-1.0,
  "reasoning": "brief reasoning for assessment"
}

Hardware guidance:
- RTX6000: Up to ~13B parameters (24GB VRAM)
- H200: Up to ~72B parameters (80GB HBM3)  
- B200: Large models 70B+ (192GB HBM3e)

Inference stack guidance:
- vLLM: Good for most transformer models, excellent batching
- SGLang: Good for structured generation, fast
- TRT-LLM: Best for NVIDIA optimized deployments
- llama.cpp: Good for CPU/mixed inference
- Transformers: Baseline, works with everything

Benchmark priority:
- high: Novel architecture, from major lab, strong community signal
- medium: Interesting but incremental, or from less known source
- low: Derivative, older architecture, or poor fit for our hardware"""


ENRICHMENT_USER_PROMPT = """Analyze this AI model and provide a structured assessment:

Model ID: {model_id}
Author: {author}
Architecture: {architecture}
Parameters: {parameters}
Task Type: {task_type}
License: {license}
Downloads: {downloads:,}
Likes: {likes:,}
Tags: {tags}

Heuristic Score: {heuristic_score:.2f}

Provide your assessment as JSON only."""


class LLMEnricher:
    """
    Enriches filtered models with LLM-generated assessments.
    """
    
    def __init__(
        self,
        client: LLMClient,
        max_models: int = 20,
        min_heuristic_score: float = 0.4,
    ):
        self.client = client
        self.max_models = max_models
        self.min_heuristic_score = min_heuristic_score
    
    def enrich(self, model: FilteredModel) -> EnrichedModel:
        """
        Enrich a single model with LLM assessment.
        """
        # Check if model qualifies for enrichment
        if model.heuristic_score_weighted < self.min_heuristic_score:
            logger.debug(
                f"Skipping enrichment for {model.raw.model_id}: "
                f"score {model.heuristic_score_weighted:.2f} below threshold"
            )
            return EnrichedModel(filtered=model)
        
        try:
            # Build prompt
            prompt = ENRICHMENT_USER_PROMPT.format(
                model_id=model.raw.model_id,
                author=model.raw.author or "Unknown",
                architecture=model.raw.architecture or "Unknown",
                parameters=self._format_params(model.raw.parameters_billions),
                task_type=model.raw.pipeline_tag or "Unknown",
                license=model.raw.license or "Unknown",
                downloads=model.raw.downloads,
                likes=model.raw.likes,
                tags=", ".join(model.raw.tags[:10]) or "None",
                heuristic_score=model.heuristic_score_weighted,
            )
            
            # Get LLM response
            response = self.client.complete(prompt, system=ENRICHMENT_SYSTEM_PROMPT)
            
            # Parse response
            enrichment = self._parse_response(response)
            
            logger.info(
                f"Enriched {model.raw.model_id}: "
                f"priority={enrichment.benchmark_priority.value}, "
                f"confidence={enrichment.confidence:.2f}"
            )
            
            return EnrichedModel(filtered=model, enrichment=enrichment)
            
        except Exception as e:
            logger.error(f"Enrichment failed for {model.raw.model_id}: {e}")
            return EnrichedModel(
                filtered=model,
                enrichment_error=str(e),
            )
    
    def enrich_batch(
        self,
        models: list[FilteredModel],
    ) -> list[EnrichedModel]:
        """
        Enrich a batch of models.
        
        Only enriches top N models above the score threshold.
        """
        # Filter and sort by score
        eligible = [
            m for m in models 
            if m.heuristic_score_weighted >= self.min_heuristic_score
        ]
        eligible.sort(key=lambda m: m.heuristic_score_weighted, reverse=True)
        
        # Limit to max_models
        to_enrich = eligible[:self.max_models]
        not_enriched = [
            m for m in models 
            if m not in to_enrich
        ]
        
        logger.info(
            f"Enriching {len(to_enrich)} of {len(models)} models "
            f"({len(not_enriched)} below threshold or over limit)"
        )
        
        # Enrich selected models
        enriched = [self.enrich(m) for m in to_enrich]
        
        # Add non-enriched models
        enriched.extend([EnrichedModel(filtered=m) for m in not_enriched])
        
        return enriched
    
    def _format_params(self, params_b: Optional[float]) -> str:
        """Format parameter count for display."""
        if params_b is None:
            return "Unknown"
        if params_b >= 1:
            return f"{params_b:.1f}B"
        return f"{params_b * 1000:.0f}M"
    
    def _parse_response(self, response: str) -> LLMEnrichment:
        """
        Parse LLM response into structured LLMEnrichment.
        
        Handles various response formats and edge cases.
        """
        # Try to extract JSON from response
        response = response.strip()
        
        # Handle markdown code blocks
        if response.startswith("```"):
            lines = response.split("\n")
            # Remove first and last lines (```json and ```)
            json_lines = [l for l in lines[1:] if not l.startswith("```")]
            response = "\n".join(json_lines)
        
        try:
            data = json.loads(response)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM response as JSON: {e}")
            # Return default enrichment on parse failure
            return LLMEnrichment(
                summary="Failed to parse LLM response",
                confidence=0.1,
            )
        
        # Parse hardware fit
        hardware_fit = []
        for hw in data.get("hardware_fit", []):
            try:
                hardware_fit.append(HardwareTier(hw))
            except ValueError:
                pass  # Skip invalid hardware tiers
        
        # Parse benchmark priority
        try:
            priority = BenchmarkPriority(data.get("benchmark_priority", "low"))
        except ValueError:
            priority = BenchmarkPriority.LOW
        
        return LLMEnrichment(
            summary=data.get("summary", "No summary provided"),
            use_cases=data.get("use_cases", []),
            hardware_fit=hardware_fit,
            inference_stacks=data.get("inference_stacks", []),
            benchmark_priority=priority,
            confidence=min(max(data.get("confidence", 0.5), 0.0), 1.0),
            reasoning=data.get("reasoning"),
        )


def create_enricher(config: dict, use_mock: bool = False) -> LLMEnricher:
    """Factory function to create an LLMEnricher from config."""
    enrichment_config = config.get("enrichment", {})
    llm_config = enrichment_config.get("llm", {})
    
    if use_mock or not enrichment_config.get("enabled", True):
        logger.info("Using mock LLM client")
        client = MockLLMClient()
    else:
        client = OpenRouterClient(
            base_url=llm_config.get("base_url", "https://openrouter.ai/api/v1"),
            model=llm_config.get("model", "anthropic/claude-3-haiku"),
            max_tokens=llm_config.get("max_tokens", 1024),
            temperature=llm_config.get("temperature", 0.3),
        )
    
    return LLMEnricher(
        client=client,
        max_models=enrichment_config.get("max_models_to_enrich", 20),
        min_heuristic_score=enrichment_config.get("min_heuristic_score", 0.4),
    )
