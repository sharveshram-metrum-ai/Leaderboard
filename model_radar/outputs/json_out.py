"""
json_out.py - JSON file output for pipeline results.

Produces a daily JSON artifact with all ranked models
and pipeline statistics.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from schemas import PipelineOutput

logger = logging.getLogger(__name__)


class JSONOutputWriter:
    """
    Writes pipeline output to JSON files.
    
    Produces timestamped JSON files with full model data
    and pipeline statistics.
    """
    
    def __init__(
        self,
        output_dir: str = "./output",
        filename_pattern: str = "model_radar_{date}.json",
    ):
        self.output_dir = Path(output_dir)
        self.filename_pattern = filename_pattern
    
    def write(self, output: PipelineOutput) -> Optional[Path]:
        """
        Write pipeline output to a JSON file.
        
        Returns the path to the written file, or None on failure.
        """
        try:
            # Ensure output directory exists
            self.output_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename
            date_str = datetime.utcnow().strftime("%Y-%m-%d")
            filename = self.filename_pattern.format(date=date_str)
            filepath = self.output_dir / filename
            
            # Serialize output
            data = self._serialize(output)
            
            # Write file
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
            
            logger.info(f"Wrote JSON output to {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"Failed to write JSON output: {e}")
            return None
    
    def _serialize(self, output: PipelineOutput) -> dict:
        """
        Serialize PipelineOutput to a JSON-compatible dict.
        """
        return {
            "metadata": {
                "generated_at": output.stats.run_date.isoformat(),
                "pipeline_version": "0.1.0",
            },
            "stats": {
                "run_date": output.stats.run_date.isoformat(),
                "models_fetched": output.stats.models_fetched,
                "models_after_filter": output.stats.models_after_hard_filter,
                "models_enriched": output.stats.models_enriched,
                "categories": {
                    "benchmark": output.stats.models_benchmark,
                    "watch": output.stats.models_watch,
                    "ignore": output.stats.models_ignore,
                },
                "errors": output.stats.errors,
            },
            "models": {
                "benchmark": [
                    self._serialize_model(m) 
                    for m in output.benchmark_models
                ],
                "watch": [
                    self._serialize_model(m) 
                    for m in output.watch_models
                ],
                "ignore": [
                    self._serialize_model(m) 
                    for m in output.ignore_models
                ],
            },
        }
    
    def _serialize_model(self, model) -> dict:
        """Serialize a RankedModel to dict."""
        return {
            "model_id": model.model_id,
            "source": model.source.value,
            "author": model.author,
            "model_name": model.model_name,
            "parameters_b": model.parameter_count_b,
            "architecture": model.architecture,
            "license": model.license,
            "downloads": model.downloads,
            "likes": model.likes,
            "scores": {
                "heuristic": round(model.heuristic_score, 3),
                "final": round(model.final_score, 3),
                "components": {
                    "heuristic": round(model.ranking_scores.heuristic_component, 3),
                    "llm_confidence": round(model.ranking_scores.llm_confidence_component, 3),
                    "hardware_relevance": round(model.ranking_scores.hardware_relevance_component, 3),
                },
            },
            "category": model.category.value,
            "enrichment": {
                "summary": model.summary,
                "use_cases": model.use_cases,
                "hardware_fit": model.hardware_fit,
                "inference_stacks": model.inference_stacks,
                "benchmark_priority": model.benchmark_priority.value if model.benchmark_priority else None,
            } if model.summary else None,
            "urls": {
                "huggingface": model.huggingface_url,
            },
            "discovered_at": model.discovered_at.isoformat(),
        }


def create_writer(config: dict) -> JSONOutputWriter:
    """Factory function to create a JSONOutputWriter from config."""
    output_config = config.get("output", {}).get("json", {})
    return JSONOutputWriter(
        output_dir=output_config.get("directory", "./output"),
        filename_pattern=output_config.get("filename_pattern", "model_radar_{date}.json"),
    )
