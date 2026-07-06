"""
Integration tests requiring a real Groq API key.

The key comes from Retail_analysis/.env (GROQ_API_KEY=...) via config.py's
dotenv loading, or from the environment directly. Tests skip cleanly (not
fail) when no key is configured.
"""

from __future__ import annotations

import pytest

from vector_rag import config
from vector_rag.generator import GroqGenerator
from vector_rag.pipeline import VectorRAGPipeline

pytestmark = pytest.mark.skipif(
    config.GROQ_API_KEY == "",
    reason="No Groq API key configured (set GROQ_API_KEY in Retail_analysis/.env)",
)


def test_groq_connection_succeeds(groq_api_key: str) -> None:
    ok, message = GroqGenerator().test_connection(groq_api_key)
    assert ok, message


def test_generate_returns_real_answer(groq_api_key: str) -> None:
    generator = GroqGenerator()
    answer = generator.generate(
        system_prompt="You are a helpful assistant.",
        user_prompt="Reply with exactly the word: pong",
        api_key=groq_api_key,
    )

    assert answer
    assert "No Groq API key configured" not in answer
    assert "Groq API error" not in answer


def test_pipeline_ask_end_to_end(groq_api_key: str) -> None:
    pipeline = VectorRAGPipeline()
    result = pipeline.ask("What was the best regression fit?", api_key=groq_api_key)

    assert result.answer
    assert "No Groq API key configured" not in result.answer
    assert len(result.chunks) > 0
