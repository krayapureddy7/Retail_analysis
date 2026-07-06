"""
generator.py — Groq LLM answer generation.

Responsibilities
----------------
* Accept a (system_prompt, user_prompt) pair and call the Groq API.
* Return the generated text string.
* Remain fully decoupled from retrieval — it does not know about chunks.

Implementation
--------------
Uses the same ``urllib``-only approach as the existing rag_chatbot.py so no
additional HTTP library is required.  The same User-Agent trick is applied to
avoid Cloudflare bot-protection 403 responses.
"""

from __future__ import annotations

import json
from urllib import error, request

from vector_rag import config
from vector_rag.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# HTTP helpers (mirrors rag_chatbot.py intentionally — no new dependency)
# ---------------------------------------------------------------------------

def _groq_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": config.GROQ_REQUEST_USER_AGENT,
    }


# ---------------------------------------------------------------------------
# GroqGenerator
# ---------------------------------------------------------------------------

class GroqGenerator:
    """
    Calls the Groq Chat Completions API to generate an answer.

    Parameters
    ----------
    model : str
        Groq model identifier (default from ``config.GROQ_MODEL``).
    max_tokens : int
        Maximum tokens in the generated response.
    temperature : float
        Sampling temperature (0 = deterministic).
    timeout : int
        HTTP request timeout in seconds.
    """

    def __init__(
        self,
        model: str = config.GROQ_MODEL,
        max_tokens: int = config.GROQ_MAX_TOKENS,
        temperature: float = config.GROQ_TEMPERATURE,
        timeout: int = 30,
    ) -> None:
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """
        Call the Groq API and return the generated answer string.

        Parameters
        ----------
        system_prompt : str
            The system role message.
        user_prompt : str
            The user role message (includes question + context).
        api_key : str
            Groq API key.
        model / max_tokens / temperature : optional overrides.

        Returns
        -------
        str
            Generated answer, or an error message string if the API fails.
        """
        if not api_key.strip():
            logger.warning("No Groq API key provided; returning fallback message.")
            return (
                "⚠️ No Groq API key configured. "
                "Enter your key in the sidebar to enable AI-powered answers."
            )

        payload = {
            "model": model or self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            "temperature": temperature if temperature is not None else self._temperature,
            "max_tokens":  max_tokens  if max_tokens  is not None else self._max_tokens,
        }

        encoded = json.dumps(payload).encode("utf-8")
        req = request.Request(
            config.GROQ_CHAT_COMPLETIONS_URL,
            data=encoded,
            headers=_groq_headers(api_key.strip()),
            method="POST",
        )

        logger.info("Generating answer with Groq model '%s'…", payload["model"])
        try:
            with request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            logger.error("Groq HTTP error %d: %s", exc.code, body[:300])
            return (
                f"Groq API error (HTTP {exc.code}). "
                "Check your API key, model name, and internet connection.\n\n"
                f"Details: {body[:400]}"
            )
        except error.URLError as exc:
            logger.error("Groq connection error: %s", exc.reason)
            return (
                "Groq API connection failed. "
                f"Check your internet connection.\n\nDetails: {exc.reason}"
            )

        choices = data.get("choices") or []
        content = choices[0].get("message", {}).get("content", "") if choices else ""
        if not content:
            return (
                "Groq API returned an unexpected response format. "
                "Check the model name and try again."
            )

        logger.info("Answer generated (%d chars).", len(content))
        return content.strip()

    def test_connection(self, api_key: str) -> tuple[bool, str]:
        """
        Send a minimal ping to verify the API key and model are valid.

        Returns
        -------
        tuple[bool, str]
            (success, message)
        """
        if not api_key.strip():
            return False, "No API key provided."

        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
        }
        encoded = json.dumps(payload).encode("utf-8")
        req = request.Request(
            config.GROQ_CHAT_COMPLETIONS_URL,
            data=encoded,
            headers=_groq_headers(api_key.strip()),
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=15) as resp:
                resp.read()
        except error.HTTPError as exc:
            if exc.code == 401:
                return False, "401 Unauthorized — check your Groq API key."
            body = exc.read().decode("utf-8", errors="ignore")
            return False, f"HTTP {exc.code}: {body[:200]}"
        except error.URLError as exc:
            return False, f"Connection failed: {exc.reason}"

        return True, f"Connected to Groq successfully (model: {self._model})."
