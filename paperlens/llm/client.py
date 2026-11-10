"""Provider-agnostic LLM Client for PaperLens.

Wraps the Anthropic API (or mock provider) with retry backoff, JSON repairs,
and strict Pydantic schema validation. Easily extensible for OpenAI or Ollama.
"""

import json
import logging
import re
import time
from typing import Type, TypeVar, Optional, Any, Dict
from pydantic import BaseModel, ValidationError

from paperlens import config
from paperlens.llm.mock import (
    get_mock_summarizer,
    get_mock_methodology,
    get_mock_novelty,
    get_mock_reproducibility,
    get_mock_critic,
    get_mock_meta_review
)

logger = logging.getLogger("paperlens.llm")
T = TypeVar("T", bound=BaseModel)


def extract_and_repair_json(text: str) -> Dict[str, Any]:
    """Extracts JSON from model response text and applies heuristic repairs.

    Handles markdown fences, leading/trailing conversational text, and common
    JSON syntax errors (such as trailing commas).
    """
    cleaned = text.strip()

    # If code fence is present, extract contents between ```json and ```
    code_fence_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    match = re.search(code_fence_pattern, cleaned, re.IGNORECASE)
    if match:
        cleaned = match.group(1).strip()
    else:
        # Otherwise find outermost curly braces
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    # Attempt 1: Direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt 2: Clean trailing commas before closing braces/brackets
    repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    # Attempt 3: Replace unescaped newlines within strings
    repaired = re.sub(r'(?<!\\)\n', r'\\n', repaired)
    try:
        return json.loads(repaired)
    except Exception as e:
        logger.error(f"Failed to parse and repair JSON. Raw text: {text[:300]}... Error: {e}")
        raise ValueError(f"Could not parse valid JSON from LLM response: {e}") from e


class LLMClient:
    """Provider-agnostic LLM Client with retries, exponential backoff, and JSON validation."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        mock_mode: Optional[bool] = None,
        max_retries: int = 3,
        initial_backoff: float = 2.0
    ):
        self.provider = (provider or config.LLM_PROVIDER).lower()
        self.model = model or config.LLM_MODEL
        self.api_key = api_key or config.ANTHROPIC_API_KEY
        self.mock_mode = (
            mock_mode if mock_mode is not None
            else (config.MOCK_MODE or not bool(self.api_key))
        )
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff

        self._anthropic_client = None
        if not self.mock_mode and self.provider == "anthropic":
            try:
                import anthropic
                self._anthropic_client = anthropic.Anthropic(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Could not initialize Anthropic client: {e}. Falling back to MOCK mode.")
                self.mock_mode = True

    def generate(
        self,
        prompt: str,
        schema_class: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        context_hints: Optional[Dict[str, Any]] = None
    ) -> T:
        """Generates structured output validated against the specified Pydantic schema.

        Args:
            prompt: User prompt content.
            schema_class: Target Pydantic model class.
            system_prompt: System prompt with instructions and rubric.
            temperature: Sampling temperature.
            context_hints: Optional auxiliary metadata (e.g., paper_title, strictness, style).

        Returns:
            An instance of schema_class.
        """
        if self.mock_mode:
            return self._generate_mock(schema_class, context_hints or {})

        schema_json = json.dumps(schema_class.model_json_schema(), indent=2)
        full_system = (
            f"{system_prompt or 'You are an expert research scientist peer reviewer.'}\n\n"
            f"CRITICAL REQUIREMENT: You MUST respond strictly with a valid JSON object matching this schema:\n"
            f"{schema_json}\n"
            f"Do not output markdown code fences, prelude, or explanations outside the JSON."
        )

        backoff = self.initial_backoff
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.info(f"Calling LLM ({self.provider}:{self.model}), attempt {attempt}/{self.max_retries}...")
                raw_response = self._call_provider(full_system, prompt, temperature)
                data = extract_and_repair_json(raw_response)
                validated = schema_class.model_validate(data)
                return validated
            except (ValidationError, ValueError, Exception) as err:
                last_error = err
                logger.warning(f"Attempt {attempt} failed: {err}. Retrying in {backoff:.1f}s...")
                time.sleep(backoff)
                backoff *= 2

        logger.error(f"All {self.max_retries} LLM attempts failed. Falling back to mock output.")
        return self._generate_mock(schema_class, context_hints or {})

    def _call_provider(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        """Dispatches prompt to configured provider."""
        if self.provider == "anthropic":
            if not self._anthropic_client:
                raise RuntimeError("Anthropic client is not initialized.")
            response = self._anthropic_client.messages.create(
                model=self.model,
                max_tokens=4096,
                temperature=temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}]
            )
            return response.content[0].text
        elif self.provider == "openai":
            # Extensible hook for OpenAI
            try:
                import openai
                client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
                resp = client.chat.completions.create(
                    model="gpt-4o",
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ]
                )
                return resp.choices[0].message.content or "{}"
            except Exception as e:
                raise RuntimeError(f"OpenAI invocation failed: {e}")
        else:
            raise NotImplementedError(f"Provider '{self.provider}' is not supported.")

    def _generate_mock(self, schema_class: Type[T], hints: Dict[str, Any]) -> T:
        """Returns realistic canned output for the given schema."""
        title = hints.get("title", "Speculative Dual-Stream Latent Attention")
        style = hints.get("style", "NeurIPS")
        strictness = hints.get("strictness", "balanced")

        schema_name = schema_class.__name__
        if schema_name == "SummarizerOutput":
            return get_mock_summarizer(title)  # type: ignore
        elif schema_name == "MethodologyOutput":
            return get_mock_methodology(strictness)  # type: ignore
        elif schema_name == "NoveltyOutput":
            return get_mock_novelty(strictness)  # type: ignore
        elif schema_name == "ReproducibilityOutput":
            return get_mock_reproducibility()  # type: ignore
        elif schema_name == "CriticOutput":
            return get_mock_critic()  # type: ignore
        elif schema_name == "MetaReviewOutput":
            return get_mock_meta_review(style, strictness)  # type: ignore

        # Fallback empty construction
        return schema_class.model_construct()
