#!/usr/bin/env python3
"""
main.py - Model Radar Pipeline Entry Point

Orchestrates the model discovery pipeline:
1. Fetch models from sources (HuggingFace, GitHub)
2. Apply hard filters to reject unsuitable models
3. Score passing models with soft heuristics
4. Enrich top models using LLM
5. Rank and categorize models
6. Output results to JSON and console

Usage:
    python main.py                    # Run with default config
    python main.py --config alt.yaml  # Use alternate config
    python main.py --mock             # Use mock LLM (no API calls)
    python main.py --dry-run          # Skip LLM enrichment entirely
"""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

from schemas import (
    FilteredModel,
    ModelCategory,
    PipelineOutput,
    PipelineStats,
)

# Import pipeline components
from sources.huggingface import HuggingFaceFetcher, create_fetcher as create_hf_fetcher
from sources.github import GitHubFetcher, create_fetcher as create_gh_fetcher
from heuristics.filters import HardFilter, create_filter
from heuristics.scoring import SoftScorer, create_scorer
from enrichment.llm import LLMEnricher, create_enricher
from ranking.rank import ModelRanker, create_ranker
from outputs.json_out import JSONOutputWriter, create_writer as create_json_writer
from outputs.console import ConsoleOutputWriter, create_writer as create_console_writer


# ─────────────────────────────────────────────────────────────
# Logging Setup
# ─────────────────────────────────────────────────────────────

def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the pipeline."""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    # Quiet down noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    path = Path(config_path)
    
    if not path.exists():
        logging.warning(f"Config file not found at {path}, using defaults")
        return {}
    
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    logging.info(f"Loaded config from {path}")
    return config or {}


# ─────────────────────────────────────────────────────────────
# Pipeline Orchestrator
# ─────────────────────────────────────────────────────────────

class ModelRadarPipeline:
    """
    Orchestrates the complete model discovery pipeline.
    
    Stages:
    1. Source Fetching - Get models from HuggingFace/GitHub
    2. Hard Filtering - Drop models that don't meet criteria
    3. Soft Scoring - Score remaining models on multiple factors
    4. LLM Enrichment - Get LLM assessments for top models
    5. Ranking - Compute final scores and categorize
    6. Output - Write JSON and console output
    """
    
    def __init__(
        self,
        config: dict,
        use_mock_llm: bool = False,
        dry_run: bool = False,
    ):
        self.config = config
        self.use_mock_llm = use_mock_llm
        self.dry_run = dry_run
        
        self.logger = logging.getLogger(__name__)
        self.stats = PipelineStats()
        
        # Initialize components
        self._init_components()
    
    def _init_components(self) -> None:
        """Initialize all pipeline components."""
        # Sources
        self.hf_fetcher = create_hf_fetcher(self.config)
        self.gh_fetcher = create_gh_fetcher(self.config)
        
        # Heuristics
        self.hard_filter = create_filter(self.config)
        self.soft_scorer = create_scorer(self.config)
        
        # Enrichment
        self.enricher = create_enricher(self.config, use_mock=self.use_mock_llm)
        
        # Ranking
        self.ranker = create_ranker(self.config)
        
        # Outputs
        self.json_writer = create_json_writer(self.config)
        self.console_writer = create_console_writer(self.config)
    
    def run(self) -> PipelineOutput:
        """
        Execute the complete pipeline.
        
        Returns PipelineOutput with all ranked models and stats.
        """
        self.logger.info("Starting Model Radar pipeline")
        # Use timezone-aware UTC datetime (replaces deprecated utcnow())
        self.stats.run_date = datetime.now(timezone.utc)
        
        try:
            # Stage 1: Fetch models
            raw_models = self._fetch_models()
            self.stats.models_fetched = len(raw_models)
            
            if not raw_models:
                self.logger.warning("No models fetched, aborting pipeline")
                return self._build_output([])
            
            # Stage 2: Hard filtering
            passed_models, rejected = self.hard_filter.filter_batch(raw_models)
            self.stats.models_after_hard_filter = len(passed_models)
            
            if not passed_models:
                self.logger.warning("All models filtered out")
                return self._build_output([])
            
            # Stage 3: Soft scoring
            scored_models = self.soft_scorer.score_batch(passed_models)
            
            # Stage 4: LLM enrichment
            if self.dry_run:
                self.logger.info("Dry run - skipping LLM enrichment")
                from schemas import EnrichedModel
                enriched_models = [EnrichedModel(filtered=m) for m in scored_models]
            else:
                enriched_models = self.enricher.enrich_batch(scored_models)
                self.stats.models_enriched = sum(
                    1 for m in enriched_models if m.is_enriched
                )
            
            # Stage 5: Ranking
            ranked_models = self.ranker.rank_batch(enriched_models)
            
            # Update stats
            self.stats.models_benchmark = sum(
                1 for m in ranked_models if m.category == ModelCategory.BENCHMARK
            )
            self.stats.models_watch = sum(
                1 for m in ranked_models if m.category == ModelCategory.WATCH
            )
            self.stats.models_ignore = sum(
                1 for m in ranked_models if m.category == ModelCategory.IGNORE
            )
            
            # Build output
            output = self._build_output(ranked_models)
            
            # Stage 6: Write outputs
            self._write_outputs(output)
            
            self.logger.info("Pipeline completed successfully")
            return output
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            self.stats.errors.append(str(e))
            raise
    
    def _fetch_models(self):
        """Fetch models from all enabled sources."""
        all_models = []
        
        # HuggingFace
        if self.config.get("sources", {}).get("huggingface", {}).get("enabled", True):
            try:
                hf_models = self.hf_fetcher.fetch_models()
                all_models.extend(hf_models)
                self.logger.info(f"Fetched {len(hf_models)} models from HuggingFace")
            except Exception as e:
                self.logger.error(f"HuggingFace fetch failed: {e}")
                self.stats.errors.append(f"HuggingFace: {e}")
        
        # GitHub (stubbed)
        if self.config.get("sources", {}).get("github", {}).get("enabled", False):
            try:
                gh_models = self.gh_fetcher.fetch_models()
                all_models.extend(gh_models)
                self.logger.info(f"Fetched {len(gh_models)} models from GitHub")
            except Exception as e:
                self.logger.error(f"GitHub fetch failed: {e}")
                self.stats.errors.append(f"GitHub: {e}")
        
        return all_models
    
    def _build_output(self, ranked_models) -> PipelineOutput:
        """Build the final pipeline output."""
        return PipelineOutput(
            stats=self.stats,
            models=ranked_models,
        )
    
    def _write_outputs(self, output: PipelineOutput) -> None:
        """Write outputs to configured destinations."""
        # JSON output
        if self.config.get("output", {}).get("json", {}).get("enabled", True):
            filepath = self.json_writer.write(output)
            if filepath:
                self.logger.info(f"JSON output written to {filepath}")
        
        # Console output
        if self.config.get("output", {}).get("console", {}).get("enabled", True):
            self.console_writer.write(output)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Model Radar - Discover and rank new AI models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )
    
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM client (no API calls)",
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip LLM enrichment entirely",
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    
    parser.add_argument(
        "--output-dir",
        help="Override output directory from config",
    )
    
    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()
    
    # Setup logging
    setup_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)
    
    # Load config
    config = load_config(args.config)
    
    # Override output dir if specified
    if args.output_dir:
        if "output" not in config:
            config["output"] = {}
        if "json" not in config["output"]:
            config["output"]["json"] = {}
        config["output"]["json"]["directory"] = args.output_dir
    
    # Run pipeline
    try:
        pipeline = ModelRadarPipeline(
            config=config,
            use_mock_llm=args.mock,
            dry_run=args.dry_run,
        )
        
        output = pipeline.run()
        
        # Return success if we found any benchmark models
        if output.stats.models_benchmark > 0:
            logger.info(
                f"Found {output.stats.models_benchmark} models worth benchmarking!"
            )
            return 0
        else:
            logger.info("No high-priority models found this run")
            return 0
            
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        return 130
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
