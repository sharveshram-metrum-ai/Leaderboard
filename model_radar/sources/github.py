"""
github.py - Fetch model releases from GitHub (stubbed).

This module is a placeholder for v1. The intent is to monitor
releases from known AI labs' GitHub organizations.

TODO(v1):
- Implement GitHub API client
- Monitor releases from: Meta, Mistral, NVIDIA, DeepSeek
- Parse release notes for model information
- Extract model cards from repos
"""

import logging
from typing import Optional

from schemas import RawModelData

logger = logging.getLogger(__name__)


class GitHubFetcher:
    """
    Fetches model releases from GitHub organizations.
    
    STUBBED FOR V0 - Returns empty list.
    
    Future implementation will:
    - Use GitHub API to monitor releases
    - Parse model cards from repos
    - Track known AI lab organizations
    """
    
    def __init__(
        self,
        orgs: Optional[list[str]] = None,
        token: Optional[str] = None,
        lookback_days: int = 7,
    ):
        """
        Initialize GitHub fetcher.
        
        Args:
            orgs: GitHub organizations to monitor
            token: GitHub API token (for higher rate limits)
            lookback_days: How far back to look for releases
        """
        self.orgs = orgs or [
            "meta-llama",
            "mistralai", 
            "NVIDIA",
            "deepseek-ai",
        ]
        self.token = token
        self.lookback_days = lookback_days
        
        logger.info(f"GitHubFetcher initialized (STUBBED) for orgs: {self.orgs}")
    
    def fetch_models(self) -> list[RawModelData]:
        """
        Fetch recent model releases from monitored organizations.
        
        STUBBED: Returns empty list.
        
        TODO(v1): Implement actual GitHub API calls:
        - GET /orgs/{org}/repos - List org repos
        - GET /repos/{owner}/{repo}/releases - Get releases
        - Parse release notes for model info
        """
        logger.warning("GitHubFetcher.fetch_models() is STUBBED - returning empty list")
        
        # TODO: Implement the following:
        # 1. For each org in self.orgs:
        #    a. List repositories
        #    b. Filter for ML/model repos (heuristics on name, topics)
        #    c. Get recent releases
        #    d. Parse release notes
        # 2. Convert to RawModelData objects
        # 3. Return list
        
        return []
    
    def _fetch_org_repos(self, org: str) -> list[dict]:
        """
        Fetch repositories for an organization.
        
        TODO(v1): Implement
        """
        raise NotImplementedError("GitHub repo fetching not implemented")
    
    def _fetch_releases(self, owner: str, repo: str) -> list[dict]:
        """
        Fetch releases for a repository.
        
        TODO(v1): Implement
        """
        raise NotImplementedError("GitHub release fetching not implemented")
    
    def _parse_release_to_model(self, release: dict, repo: dict) -> Optional[RawModelData]:
        """
        Parse a GitHub release into a RawModelData object.
        
        TODO(v1): Implement parsing logic
        """
        raise NotImplementedError("Release parsing not implemented")


def create_fetcher(config: dict) -> GitHubFetcher:
    """Factory function to create a GitHubFetcher from config."""
    gh_config = config.get("sources", {}).get("github", {})
    
    # Token from environment would be loaded here
    # token = os.environ.get("GITHUB_TOKEN")
    
    return GitHubFetcher(
        orgs=gh_config.get("orgs"),
        lookback_days=config.get("sources", {}).get("huggingface", {}).get("lookback_days", 7),
    )
