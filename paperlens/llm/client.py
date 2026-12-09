"""Provider-agnostic LLM Client for PaperLens."""

import json
import logging
import re
import time
from typing import Type, TypeVar, Optional, Any, Dict

import requests
from pydantic import BaseModel, ValidationError

from paperlens import config
from paperlens.llm.mock import (
    get_mock_summarizer,
    get_mock_methodology,
    get_mock_novelty,
    get_mock_reproducibility,
    get_mock_critic,
    get_mock_meta_review,
)

logger = logging.getLogger("paperlens.llm")
T = TypeVar("T", bound=BaseModel)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _extract_balanced_json(text: str) -> str:
    """Extracts the first balanced top-level JSON object from arbitrary text."""
    start = text.find("{")
    if start == -1:
        return text.strip()

    depth = 0
    in_string = False
    escape = False

    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]

    end = text.rfind("}")
    if end > start:
        return text[start : end + 1]
    return text[start:].strip()


def _escape_newlines_in_strings(text: str) -> str:
    """Escapes raw newlines/tabs only inside JSON string literals."""
    out = []
    in_string = False
    escape = False
    for ch in text:
        if escape:
            out.append(ch)
            escape = False
            continue
        if ch == "\\" and in_string:
            out.append(ch)
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string and ch == "\n":
            out.append("\\n")
        elif in_string and ch == "\r":
            out.append("\\r")
        elif in_string and ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    return "".join(out)


def extract_and_repair_json(text: str) -> Dict[str, Any]:
    """Extracts a JSON object from LLM text output and repairs common syntax issues."""
    cleaned = text.strip()

    code_fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if code_fence:
        cleaned = code_fence.group(1).strip()

    cleaned = _extract_balanced_json(cleaned)

    for candidate in (
        cleaned,
        re.sub(r",\s*([}\]])", r"\1", cleaned),
        _escape_newlines_in_strings(re.sub(r",\s*([}\]])", r"\1", cleaned)),
    ):
        try:
            parsed = json.loads(candidate, strict=False)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    logger.error("Failed to parse and repair JSON from LLM output (first 300 chars): %s", text[:300])
    raise ValueError("Could not parse valid JSON object from LLM response.")


class LLMClient:
    """Provider-agnostic LLM Client with retries, exponential backoff, and structured JSON output."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        mock_mode: Optional[bool] = None,
        max_retries: int = 3,
        initial_backoff: float = 2.0,
    ):
        self.provider = (provider or config.LLM_PROVIDER).lower()
        self.model = model or config.LLM_MODEL
        configured_keys = {
            "gemini": config.GEMINI_API_KEY,
            "anthropic": config.ANTHROPIC_API_KEY,
            "openai": config.OPENAI_API_KEY,
        }
        self.api_key = (api_key if api_key is not None else configured_keys.get(self.provider, "")).strip()
        self.mock_mode = (
            mock_mode
            if mock_mode is not None
            else (config.MOCK_MODE or not bool(self.api_key))
        )
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff

        self._anthropic_client = None
        if not self.mock_mode and self.provider == "gemini" and not self.api_key:
            raise ValueError("Gemini API key is required when mock mode is disabled.")
        if not self.mock_mode and self.provider == "anthropic":
            if not self.api_key:
                raise ValueError("Anthropic API key is required when mock mode is disabled.")
            try:
                import anthropic
                self._anthropic_client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                logger.info("anthropic SDK not installed; using direct HTTPS client for Anthropic API.")
            except Exception as exc:
                logger.warning("Anthropic SDK init error (%s); using direct HTTPS client.", exc)

    def generate(
        self,
        prompt: str,
        schema_class: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
        context_hints: Optional[Dict[str, Any]] = None,
    ) -> T:
        """Generates structured output validated against the specified Pydantic schema.

        Raises RuntimeError / ValueError in live mode if all retry attempts fail,
        rather than silently substituting mock data.
        """
        if self.mock_mode:
            return self._generate_mock(schema_class, context_hints or {})

        if self.provider in ("anthropic", "gemini") and not self.api_key:
            raise ValueError(f"No {self.provider.title()} API key configured. Enable mock mode or enter a valid API key.")

        schema_dict = schema_class.model_json_schema()
        schema_json = json.dumps(schema_dict, indent=2)
        base_system = system_prompt or "You are an expert research scientist peer reviewer."
        full_system = (
            f"{base_system}\n\n"
            f"CRITICAL OUTPUT REQUIREMENT:\n"
            f"Return strictly valid JSON conforming to this Pydantic schema:\n{schema_json}\n"
            f"Every required field must be populated directly from the paper text provided. "
            f"Do not output prose or markdown fences outside the JSON."
        )

        backoff = self.initial_backoff
        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.info("Calling LLM (%s:%s), attempt %d/%d", self.provider, self.model, attempt, self.max_retries)
                payload = self._call_provider(
                    system_prompt=full_system,
                    user_prompt=prompt,
                    temperature=temperature,
                    schema_class=schema_class,
                    schema_dict=schema_dict,
                )
                if isinstance(payload, dict):
                    return schema_class.model_validate(payload)
                data = extract_and_repair_json(payload)
                return schema_class.model_validate(data)
            except (ValidationError, ValueError, RuntimeError, requests.RequestException) as err:
                last_error = err
                err_msg = str(err)
                # Do not retry authentication errors
                if "401" in err_msg or "authentication" in err_msg.lower() or "invalid x-api-key" in err_msg.lower():
                    raise RuntimeError(f"Authentication failed for {self.provider}: {err_msg}") from err
                logger.warning("Attempt %d/%d failed: %s", attempt, self.max_retries, err_msg)
                if attempt < self.max_retries:
                    time.sleep(backoff)
                    backoff *= 2

        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts ({self.provider}:{self.model}): {last_error}"
        ) from last_error

    def _call_provider(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        schema_class: Type[T],
        schema_dict: Dict[str, Any],
    ) -> Any:
        """Dispatches prompt to configured provider, preferring native structured tool output."""
        if self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_prompt, temperature, schema_class, schema_dict)
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt, temperature)
        if self.provider == "openai":
            return self._call_openai(system_prompt, user_prompt, temperature)
        if self.provider == "ollama":
            return self._call_ollama(system_prompt, user_prompt, temperature)
        raise NotImplementedError(f"Provider '{self.provider}' is not supported.")

    def _call_gemini(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        """Calls the Gemini generateContent API and requests JSON output."""
        url = GEMINI_API_URL.format(model=self.model)
        response = requests.post(
            url,
            headers={"x-goog-api-key": self.api_key},
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "responseMimeType": "application/json",
                },
            },
            timeout=120,
        )
        if response.status_code == 429:
            raise RuntimeError("Gemini API rate limit exceeded (429).")
        if response.status_code in (401, 403):
            raise RuntimeError(f"Gemini API authentication failed ({response.status_code}).")
        if response.status_code >= 400:
            raise RuntimeError(f"Gemini API error ({response.status_code}): {response.text[:300]}")

        candidates = response.json().get("candidates", [])
        for candidate in candidates:
            parts = candidate.get("content", {}).get("parts", [])
            for part in parts:
                if isinstance(part.get("text"), str):
                    return part["text"]
        raise ValueError("Gemini response contained no usable text content.")

    def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        schema_class: Type[T],
        schema_dict: Dict[str, Any],
    ) -> Any:
        """Calls Anthropic Messages API using tool-use schema enforcement with text fallback."""
        tool_name = f"submit_{schema_class.__name__.lower()}"
        tools = [
            {
                "name": tool_name,
                "description": f"Submit the structured {schema_class.__name__} evaluation.",
                "input_schema": schema_dict,
            }
        ]
        tool_choice = {"type": "tool", "name": tool_name}

        if self._anthropic_client is not None:
            try:
                response = self._anthropic_client.messages.create(
                    model=self.model,
                    max_tokens=8192,
                    temperature=temperature,
                    system=system_prompt,
                    tools=tools,
                    tool_choice=tool_choice,
                    messages=[{"role": "user", "content": user_prompt}],
                )
            except Exception as exc:
                raise RuntimeError(f"Anthropic API request failed: {exc}") from exc
            for block in response.content:
                if getattr(block, "type", None) == "tool_use" and isinstance(getattr(block, "input", None), dict):
                    return block.input
            for block in response.content:
                if getattr(block, "type", None) == "text":
                    return block.text
            raise ValueError("Anthropic response contained neither tool_use nor text content.")

        # Direct HTTPS fallback via requests when anthropic SDK is not installed
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        body = {
            "model": self.model,
            "max_tokens": 8192,
            "temperature": temperature,
            "system": system_prompt,
            "tools": tools,
            "tool_choice": tool_choice,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = requests.post(ANTHROPIC_API_URL, headers=headers, json=body, timeout=120)
        if resp.status_code == 429:
            raise RuntimeError("Anthropic API rate limit exceeded (429).")
        if resp.status_code == 401:
            raise RuntimeError("Invalid Anthropic API key (401).")
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic API error ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        for block in data.get("content", []):
            if block.get("type") == "tool_use" and isinstance(block.get("input"), dict):
                return block["input"]
        for block in data.get("content", []):
            if block.get("type") == "text":
                return block.get("text", "")
        raise ValueError("Anthropic HTTPS response contained no usable content.")

    def _call_openai(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        """Calls OpenAI Chat Completions API in JSON mode."""
        try:
            import openai
        except ImportError as exc:
            raise RuntimeError("openai package is not installed.") from exc

        client = openai.OpenAI(api_key=self.api_key or config.OPENAI_API_KEY)
        resp = client.chat.completions.create(
            model=self.model if not self.model.startswith("gemini-") else "gpt-4o",
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content or "{}"

    def _call_ollama(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        """Calls a local Ollama server in JSON mode."""
        resp = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {"temperature": temperature},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "{}")

    def _generate_mock(self, schema_class: Type[T], hints: Dict[str, Any]) -> T:
        """Returns realistic canned output for the given schema."""
        title = hints.get("title", "Speculative Dual-Stream Latent Attention")
        style = hints.get("style", "NeurIPS")
        strictness = hints.get("strictness", "balanced")

        schema_name = schema_class.__name__
        if schema_name == "SummarizerOutput":
            return get_mock_summarizer(title)  # type: ignore
        if schema_name == "MethodologyOutput":
            return get_mock_methodology(strictness)  # type: ignore
        if schema_name == "NoveltyOutput":
            return get_mock_novelty(strictness)  # type: ignore
        if schema_name == "ReproducibilityOutput":
            return get_mock_reproducibility()  # type: ignore
        if schema_name == "CriticOutput":
            return get_mock_critic()  # type: ignore
        if schema_name == "MetaReviewOutput":
            return get_mock_meta_review(style, strictness)  # type: ignore

        return schema_class.model_construct()
