"""
huggingface.py - Fetch new and trending models from HuggingFace Hub.

Uses the HuggingFace API to discover models:
- /api/models - List models with filtering
- /api/models/{model_id} - Get detailed model info
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import httpx

from schemas import DataSource, RawModelData

logger = logging.getLogger(__name__)


class HuggingFaceFetcher:
    """
    Fetches model metadata from HuggingFace Hub API.
    
    Supports:
    - Fetching recently created models
    - Fetching trending models
    - Extracting parameter counts from model configs
    """
    
    def __init__(
        self,
        base_url: str = "https://huggingface.co/api",
        lookback_days: int = 7,
        max_models: int = 100,
        task_types: Optional[list[str]] = None,
        timeout: float = 30.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.lookback_days = lookback_days
        self.max_models = max_models
        self.task_types = task_types or ["text-generation"]
        self.timeout = timeout
        self._client: Optional[httpx.Client] = None
    
    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client
    
    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None
    
    def fetch_models(self) -> list[RawModelData]:
        """
        Fetch new and trending models from the last N days.
        
        Returns a deduplicated list of RawModelData objects.
        """
        models: dict[str, RawModelData] = {}
        
        # Fetch by task type
        for task in self.task_types:
            try:
                task_models = self._fetch_by_task(task)
                for model in task_models:
                    if model.model_id not in models:
                        models[model.model_id] = model
            except Exception as e:
                logger.error(f"Error fetching task '{task}': {e}")
        
        # Also fetch trending models
        try:
            trending = self._fetch_trending()
            for model in trending:
                if model.model_id not in models:
                    models[model.model_id] = model
        except Exception as e:
            logger.error(f"Error fetching trending models: {e}")
        
        logger.info(f"Fetched {len(models)} unique models from HuggingFace")
        return list(models.values())
    
    def _fetch_by_task(self, task: str) -> list[RawModelData]:
        """Fetch models for a specific task type."""
        params = {
            "pipeline_tag": task,
            "sort": "lastModified",
            "direction": "-1",
            "limit": self.max_models,
            "full": "true",  # Get full model info including config
        }
        
        response = self.client.get(f"{self.base_url}/models", params=params)
        response.raise_for_status()
        
        models = []
        # Use timezone-aware UTC datetime to avoid comparison errors with parsed timestamps
        cutoff_date = datetime.now(timezone.utc) - timedelta(days=self.lookback_days)
        
        for item in response.json():
            model = self._parse_model(item)
            if model:
                # Filter by date if we have lastModified
                # Ensure both datetimes are timezone-aware for comparison
                if model.last_modified:
                    last_mod = _ensure_utc_aware(model.last_modified)
                    if last_mod < cutoff_date:
                        continue
                models.append(model)
        
        return models
    
    def _fetch_trending(self) -> list[RawModelData]:
        """Fetch currently trending models."""
        params = {
            "sort": "likes7d",  # Sort by likes in last 7 days
            "direction": "-1",
            "limit": self.max_models,
            "full": "true",
        }
        
        response = self.client.get(f"{self.base_url}/models", params=params)
        response.raise_for_status()
        
        models = []
        for item in response.json():
            model = self._parse_model(item)
            if model:
                models.append(model)
        
        return models
    
    def _parse_model(self, data: dict) -> Optional[RawModelData]:
        """Parse API response into RawModelData."""
        try:
            model_id = data.get("id") or data.get("modelId")
            if not model_id:
                return None
            
            # Extract author and model name
            parts = model_id.split("/", 1)
            if len(parts) == 2:
                author, model_name = parts
            else:
                author = None
                model_name = model_id
            
            # Parse timestamps
            created_at = self._parse_datetime(data.get("createdAt"))
            last_modified = self._parse_datetime(data.get("lastModified"))
            
            # Extract parameter count from various sources
            param_count = self._extract_parameter_count(data)
            
            # Extract architecture from tags or config
            architecture = self._extract_architecture(data)
            
            # Calculate trending score from recent activity
            trending_score = self._calculate_trending_score(data)
            
            return RawModelData(
                model_id=model_id,
                source=DataSource.HUGGINGFACE,
                author=author,
                model_name=model_name,
                tags=data.get("tags", []),
                pipeline_tag=data.get("pipeline_tag"),
                license=self._extract_license(data),
                downloads=data.get("downloads", 0),
                likes=data.get("likes", 0),
                trending_score=trending_score,
                parameter_count=param_count,
                architecture=architecture,
                created_at=created_at,
                last_modified=last_modified,
                config=data.get("config"),
            )
        except Exception as e:
            logger.warning(f"Failed to parse model: {e}")
            return None
    
    def _parse_datetime(self, value: Optional[str]) -> Optional[datetime]:
        """
        Parse ISO datetime string into a timezone-aware UTC datetime.
        
        HuggingFace API may return timestamps with or without timezone info.
        We normalize all timestamps to UTC-aware datetimes to prevent
        comparison errors between offset-naive and offset-aware objects.
        """
        if not value:
            return None
        try:
            # Handle various ISO formats - normalize Z suffix
            if value.endswith("Z"):
                value = value[:-1] + "+00:00"
            
            parsed = datetime.fromisoformat(value)
            
            # Force UTC if tzinfo is missing (HuggingFace assumes UTC)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            
            return parsed
        except (ValueError, TypeError):
            return None
    
    def _extract_parameter_count(self, data: dict) -> Optional[int]:
        """
        Extract parameter count from model data.
        
        Tries multiple sources:
        1. safetensors metadata
        2. Model config
        3. Tags (e.g., "7B", "13B")
        """
        # Try safetensors metadata first
        safetensors = data.get("safetensors")
        if safetensors and isinstance(safetensors, dict):
            total = safetensors.get("total")
            if total:
                return int(total)
        
        # Try config
        config = data.get("config") or {}
        if "num_parameters" in config:
            return int(config["num_parameters"])
        
        # Try to infer from model ID or tags
        model_id = data.get("id", "").lower()
        tags = [t.lower() for t in data.get("tags", [])]
        all_text = model_id + " " + " ".join(tags)
        
        # Common parameter count patterns
        size_patterns = [
            ("405b", 405_000_000_000),
            ("180b", 180_000_000_000),
            ("140b", 140_000_000_000),
            ("70b", 70_000_000_000),
            ("72b", 72_000_000_000),
            ("65b", 65_000_000_000),
            ("34b", 34_000_000_000),
            ("33b", 33_000_000_000),
            ("30b", 30_000_000_000),
            ("27b", 27_000_000_000),
            ("22b", 22_000_000_000),
            ("14b", 14_000_000_000),
            ("13b", 13_000_000_000),
            ("12b", 12_000_000_000),
            ("8b", 8_000_000_000),
            ("7b", 7_000_000_000),
            ("3b", 3_000_000_000),
            ("2b", 2_000_000_000),
            ("1.5b", 1_500_000_000),
            ("1b", 1_000_000_000),
            ("500m", 500_000_000),
            ("350m", 350_000_000),
            ("125m", 125_000_000),
        ]
        
        for pattern, count in size_patterns:
            if pattern in all_text:
                return count
        
        return None
    
    def _extract_architecture(self, data: dict) -> Optional[str]:
        """Extract model architecture from tags or config."""
        # Check config first
        config = data.get("config") or {}
        if "model_type" in config:
            return config["model_type"]
        if "architectures" in config and config["architectures"]:
            return config["architectures"][0]
        
        # Infer from tags
        tags = [t.lower() for t in data.get("tags", [])]
        model_id = data.get("id", "").lower()
        
        architectures = [
            "llama", "mistral", "mixtral", "qwen", "falcon", 
            "gemma", "phi", "mamba", "rwkv", "gpt2", "gpt-neo",
            "bloom", "opt", "pythia", "stablelm", "starcoder",
        ]
        
        for arch in architectures:
            if arch in model_id or arch in tags:
                return arch
        
        return None
    
    def _extract_license(self, data: dict) -> Optional[str]:
        """Extract license from tags or dedicated field."""
        # Direct field
        if "license" in data:
            return data["license"]
        
        # Check tags for license info
        tags = data.get("tags", [])
        license_prefixes = ["license:", "license-"]
        
        for tag in tags:
            tag_lower = tag.lower()
            for prefix in license_prefixes:
                if tag_lower.startswith(prefix):
                    return tag[len(prefix):]
        
        return None
    
    def _calculate_trending_score(self, data: dict) -> Optional[float]:
        """
        Calculate a trending score based on recent activity.
        
        Higher score = more trending.
        """
        likes_7d = data.get("likes7d", 0)
        downloads_7d = data.get("downloads7d", 0)
        
        # If we don't have 7-day data, estimate from totals
        if likes_7d == 0 and downloads_7d == 0:
            total_likes = data.get("likes", 0)
            total_downloads = data.get("downloads", 0)
            # Rough estimate: assume 20% of activity is recent
            likes_7d = total_likes * 0.2
            downloads_7d = total_downloads * 0.2
        
        # Normalize and combine (downloads matter more)
        # These are rough heuristics; adjust based on observation
        likes_score = min(likes_7d / 1000, 1.0)  # Cap at 1000 likes
        downloads_score = min(downloads_7d / 100000, 1.0)  # Cap at 100k downloads
        
        return 0.3 * likes_score + 0.7 * downloads_score


def _ensure_utc_aware(dt: Optional[datetime]) -> Optional[datetime]:
    """
    Ensure a datetime is UTC-aware. If naive, assume UTC.
    
    This helper prevents runtime errors when comparing datetimes
    that may have mixed timezone awareness.
    """
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def create_fetcher(config: dict) -> HuggingFaceFetcher:
    """Factory function to create a HuggingFaceFetcher from config."""
    hf_config = config.get("sources", {}).get("huggingface", {})
    return HuggingFaceFetcher(
        base_url=hf_config.get("base_url", "https://huggingface.co/api"),
        lookback_days=hf_config.get("lookback_days", 7),
        max_models=hf_config.get("max_models_per_fetch", 100),
        task_types=hf_config.get("task_types"),
    )
