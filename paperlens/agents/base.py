"""Base agent architecture for PaperLens.

Provides common structure, prompt hydration, LLM interaction, and JSON validation
for all downstream reviewing agents.
"""

import logging
from pathlib import Path
from typing import Type, TypeVar, Optional, Dict, Any
from pydantic import BaseModel

from paperlens import config
from paperlens.llm.client import LLMClient

logger = logging.getLogger("paperlens.agents")
T = TypeVar("T", bound=BaseModel)


class Agent:
    """Abstract base class for all PaperLens review agents."""

    def __init__(
        self,
        name: str,
        prompt_filename: str,
        output_schema: Type[T],
        llm_client: Optional[LLMClient] = None
    ):
        self.name = name
        self.output_schema = output_schema
        self.llm_client = llm_client or LLMClient()
        self.prompt_template = self._load_prompt(prompt_filename)

    def _load_prompt(self, filename: str) -> str:
        """Loads prompt file from the configured prompts directory."""
        path = config.PROMPTS_DIR / filename
        if path.exists():
            return path.read_text(encoding="utf-8")
        logger.warning(f"Prompt file {path} not found. Using fallback generic prompt.")
        return "You are an AI research paper reviewer. Output strictly valid JSON."

    def build_system_prompt(self, style: str, strictness: str) -> str:
        """Hydrates the system prompt with style and strictness variables."""
        return self.prompt_template.format(
            style=style,
            strictness=strictness
        )

    def run(
        self,
        input_data: str,
        style: str = "NeurIPS",
        strictness: str = "balanced",
        context_hints: Optional[Dict[str, Any]] = None
    ) -> T:
        """Executes the agent logic against input data and returns a validated Pydantic model.

        Args:
            input_data: Formatted text or query content to analyze.
            style: Conference review style ("NeurIPS", "ICLR", "ACL", "Friendly mentor").
            strictness: Evaluation strictness ("lenient", "balanced", "harsh").
            context_hints: Additional metadata for prompt construction or mock fallbacks.

        Returns:
            Validated Pydantic model matching self.output_schema.
        """
        system_prompt = self.build_system_prompt(style=style, strictness=strictness)
        hints = context_hints or {}
        hints.setdefault("style", style)
        hints.setdefault("strictness", strictness)

        return self.llm_client.generate(
            prompt=input_data,
            schema_class=self.output_schema,
            system_prompt=system_prompt,
            context_hints=hints
        )
