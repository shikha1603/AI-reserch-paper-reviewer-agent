"""Unit tests for parser accuracy, JSON repair, BM25 retrieval, and cache isolation."""

from types import SimpleNamespace

import pytest

from paperlens.agents.base import Agent
from paperlens.agents.parser_agent import ParserAgent, clean_extracted_text
from paperlens.core import cache
from paperlens.core.retrieval import PaperRetriever
from paperlens.core.schemas import SummarizerOutput
from paperlens.llm.client import LLMClient, extract_and_repair_json


def test_extract_and_repair_multiline_json():
    raw = """Here is the output:
```json
{
  "summary": "Line one\nLine two",
  "problem_statement": "Quadratic attention cost",
  "key_idea": "Low-rank projection",
  "main_contributions": ["Fast inference", "Bounded error",]
}
```"""
    parsed = extract_and_repair_json(raw)
    assert parsed["problem_statement"] == "Quadratic attention cost"
    assert len(parsed["main_contributions"]) == 2


def test_live_llm_client_does_not_silently_fallback_to_mock():
    with pytest.raises(ValueError):
        LLMClient(provider="anthropic", api_key="", mock_mode=False)

    client = LLMClient(provider="anthropic", api_key="invalid-test-key", mock_mode=False, max_retries=1)

    def fail_call(*args, **kwargs):
        raise RuntimeError("Invalid Anthropic API key (401).")

    client._call_provider = fail_call  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Authentication failed"):
        client.generate("test prompt", SummarizerOutput)


def test_live_llm_client_retries_provider_sdk_errors(monkeypatch):
    client = LLMClient(
        provider="anthropic",
        api_key="test-key",
        mock_mode=False,
        max_retries=2,
        initial_backoff=0,
    )
    attempts = 0
    expected = SummarizerOutput(
        summary="summary",
        problem_statement="problem",
        key_idea="idea",
        main_contributions=["contribution"],
    ).model_dump()

    class ProviderSDKError(Exception):
        pass

    class FakeMessages:
        def create(self, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ProviderSDKError("temporary provider failure")
            return SimpleNamespace(content=[SimpleNamespace(type="tool_use", input=expected)])

    client._anthropic_client = SimpleNamespace(messages=FakeMessages())

    result = client.generate("test prompt", SummarizerOutput)

    assert result.model_dump() == expected
    assert attempts == 2


def test_gemini_client_sends_json_generation_request(monkeypatch):
    client = LLMClient(provider="gemini", model="gemini-2.5-flash", api_key="test-key", mock_mode=False)
    captured = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
                return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr("paperlens.llm.client.requests.post", fake_post)

    result = client._call_gemini("system", "user", 0.2)

    assert result == '{"ok": true}'
    assert captured["url"].endswith("/models/gemini-2.5-flash:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "test-key"
    assert captured["json"]["generationConfig"]["responseMimeType"] == "application/json"


def test_parser_strips_arxiv_stamp_and_parses_numbered_headings():
    raw = """arXiv:2401.00001v1 [cs.LG] 1 Jan 2024
1

Sparse Attention via Adaptive Routing
Jane Doe, John Smith
Stanford University

Abstract
We propose an adaptive rou-
ting mechanism for long contexts.

1 Introduction
Transformers suffer from quadratic memory complexity.

2. Methodology
We route tokens dynamically to sparse heads.

3. Experiments and Evaluation
Evaluated on PG-19 and LongBench.

4. Limitations
Limited to decoder-only models.

5. Conclusion
Adaptive routing reduces latency.
"""
    cleaned = clean_extracted_text(raw)
    assert "arXiv:2401.00001v1" not in cleaned
    assert "routing mechanism" in cleaned

    parser = ParserAgent(llm_client=LLMClient(mock_mode=True))
    parsed = parser.parse(raw, source_type="arxiv")
    assert parsed.title == "Sparse Attention via Adaptive Routing"
    assert parsed.authors == ["Jane Doe", "John Smith"]
    assert "adaptive routing mechanism" in parsed.abstract
    assert "Introduction" in parsed.sections
    assert "Method" in parsed.sections
    assert "Experiments" in parsed.sections
    assert "Limitations" in parsed.sections
    assert "Conclusion" in parsed.sections

def test_parser_extracts_lowercase_abstract_heading():
    raw = """Paper Title
Jane Doe
abstract
This paragraph is the paper abstract and describes the proposed method.
1 Introduction
This paragraph introduces the research problem.
"""

    result = ParserAgent(llm_client=LLMClient(mock_mode=True))._heuristic_split(raw)

    assert result["abstract"] == "This paragraph is the paper abstract and describes the proposed method."


def test_resolve_sections_falls_back_to_body():
    parser = ParserAgent(llm_client=LLMClient(mock_mode=True))
    parsed = parser.parse("Some Title\nAuthor One\nPlain body paragraph with hyperparameters lr=1e-4.", source_type="text")
    resolved = Agent.resolve_sections(parsed, ["Experiments", "Method"], max_chars=500)
    assert "hyperparameters lr=1e-4" in resolved


def test_bm25_retriever_ranks_relevant_section_first():
    retriever = PaperRetriever(chunk_size=300, chunk_overlap=50)
    retriever.use_dense = False  # Force BM25 path deterministically
    retriever.build_from_sections({
        "Introduction": "Large language models are widely used for dialogue and coding tasks.",
        "Experiments": "We train with AdamW optimizer, learning rate 3e-4, batch size 64, and random seed 42 on 8x A100 GPUs.",
        "Conclusion": "Future work will explore multimodal architectures.",
    })
    out = retriever.retrieve("learning rate batch size random seed A100", top_k=1)
    assert "AdamW" in out
    assert "seed 42" in out


def test_cache_key_separates_mock_and_live():
    p_mock = cache._get_cache_path("hash123", "NeurIPS", "balanced", mode_key="mock")
    p_live = cache._get_cache_path("hash123", "NeurIPS", "balanced", mode_key="live_gemini_gemini-2.5-flash")
    assert p_mock != p_live
