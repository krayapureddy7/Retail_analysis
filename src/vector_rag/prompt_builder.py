"""
prompt_builder.py — Construct LLM prompts from retrieved chunks.

Design
------
* Produces a ``(system_prompt, user_prompt)`` pair ready for any chat LLM.
* The system prompt enforces strict grounding: answer only from context, never
  invent numbers, cite sources when available, admit missing information.
* The user prompt injects retrieved context + optional chat history + question.
* All formatting logic lives here; the generator stays format-agnostic.

Extension points
----------------
* Add a ``PromptTemplate`` ABC to support Jinja2 or LangChain-style templates.
* Add multi-turn memory by passing a full conversation object.
"""

from __future__ import annotations

from vector_rag.retriever import RetrievedChunk
from vector_rag.utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Prompt constants
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a retail inventory and demand-forecasting assistant. "
    "Answer exclusively from the retrieved context provided below — "
    "never invent statistics, figures, or facts not present in the context. "
    "When the context contains specific numbers (percentages, dollar amounts, "
    "model metrics, counts), state them explicitly. "
    "If the context does not contain information needed to answer the question, "
    "say so clearly and briefly describe what kinds of questions you can answer. "
    "Cite the document source when available (e.g., 'According to [source]…'). "
    "Keep answers concise: 3–5 bullet points. "
    "Focus on stockout risk, overstock risk, sales performance, inventory actions, "
    "and demand forecasting."
)

_NO_CONTEXT_NOTE = (
    "No relevant context was retrieved for this question. "
    "Please answer that no relevant information is available "
    "and suggest the user rephrase or check the knowledge base."
)


# ---------------------------------------------------------------------------
# PromptBuilder
# ---------------------------------------------------------------------------

class PromptBuilder:
    """
    Build (system_prompt, user_prompt) pairs for the Groq generator.

    Parameters
    ----------
    system_prompt : str | None
        Override the default system prompt.
    max_context_chars : int
        Hard cap on total retrieved-context characters sent to the LLM.
    max_history_messages : int
        Maximum number of past messages to include in the prompt.
    max_history_chars : int
        Hard cap on the serialized chat history string.
    """

    def __init__(
        self,
        system_prompt: str | None = None,
        max_context_chars: int = 3000,
        max_history_messages: int = 6,
        max_history_chars: int = 1200,
    ) -> None:
        self._system_prompt = system_prompt or _SYSTEM_PROMPT
        self._max_context_chars = max_context_chars
        self._max_history_messages = max_history_messages
        self._max_history_chars = max_history_chars

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def build(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        chat_history: list[dict[str, str]] | None = None,
    ) -> tuple[str, str]:
        """
        Return ``(system_prompt, user_prompt)``.

        Parameters
        ----------
        question : str
            Current user question.
        chunks : list[RetrievedChunk]
            Retrieved context chunks (ordered by descending similarity).
        chat_history : list[dict] | None
            Previous messages in ``[{"role": ..., "content": ...}, …]`` format.

        Returns
        -------
        tuple[str, str]
            ``(system_prompt, user_prompt)`` — ready to pass to the generator.
        """
        context_block = self._build_context_block(chunks)
        history_block = self._build_history_block(chat_history)

        user_prompt = (
            f"Recent chat history:\n{history_block or 'No previous messages.'}\n\n"
            f"Retrieved context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer based on the retrieved context above."
        )

        logger.debug(
            "Prompt built: %d context chars, %d history chars.",
            len(context_block),
            len(history_block),
        )
        return self._system_prompt, user_prompt

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_context_block(self, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return _NO_CONTEXT_NOTE

        lines: list[str] = []
        remaining = self._max_context_chars

        for chunk in chunks:
            source = chunk.metadata.get("source", chunk.source or "unknown")
            # Use the filename only (not the full path) to keep prompts readable.
            try:
                from pathlib import Path
                source_label = Path(source).name
            except Exception:
                source_label = source

            item = f"[{source_label}] {chunk.text}"
            item = item[:remaining]
            if item:
                lines.append(item)
                remaining -= len(item)
            if remaining <= 0:
                break

        return "\n\n".join(lines)

    def _build_history_block(
        self, chat_history: list[dict[str, str]] | None
    ) -> str:
        if not chat_history:
            return ""

        recent = chat_history[-self._max_history_messages :]
        lines: list[str] = []

        for message in recent:
            role = message.get("role", "user")
            content = str(message.get("content", "")).strip()
            if role not in {"user", "assistant"} or not content:
                continue
            lines.append(f"{role}: {content}")

        combined = "\n".join(lines)
        return combined[-self._max_history_chars :]
