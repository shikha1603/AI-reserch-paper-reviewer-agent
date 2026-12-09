"""Configuration module for PaperLens.

Loads settings from environment variables and provides centralized application defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# LLM Configuration
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").strip()
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "").strip()
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()

# Mock Mode Configuration
_mock_raw = os.getenv("MOCK_MODE", "").strip().lower()
_provider_api_key = {
	"gemini": GEMINI_API_KEY,
	"anthropic": ANTHROPIC_API_KEY,
	"openai": OPENAI_API_KEY,
}.get(LLM_PROVIDER.lower(), "")
MOCK_MODE: bool = _mock_raw in ("true", "1", "yes") or not bool(_provider_api_key)

# Storage & Cache Configuration
CACHE_DIR: Path = BASE_DIR / os.getenv("CACHE_DIR", ".cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

PROMPTS_DIR: Path = BASE_DIR / "prompts"
SAMPLES_DIR: Path = BASE_DIR / "samples"

# Context Budget & RAG Settings
MAX_CONTEXT_TOKENS: int = int(os.getenv("MAX_CONTEXT_TOKENS", "12000"))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K_CHUNKS: int = int(os.getenv("TOP_K_CHUNKS", "5"))

# Review Settings
REVIEW_STYLES = ["NeurIPS", "ICLR", "ACL", "Friendly mentor"]
STRICTNESS_LEVELS = ["lenient", "balanced", "harsh"]

DEFAULT_REVIEW_STYLE: str = os.getenv("DEFAULT_REVIEW_STYLE", "NeurIPS")
DEFAULT_STRICTNESS: str = os.getenv("DEFAULT_STRICTNESS", "balanced")
