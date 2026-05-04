"""Ollama provider — local models via the Ollama REST API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from promptdiff.config import get_settings
from promptdiff.providers.base import BaseProvider, CompletionResponse

if TYPE_CHECKING:
    from promptdiff.models.suite import ProviderConfig

_HTTP_OK = 200


class OllamaProvider(BaseProvider):
    """
    Calls the Ollama local API (http://localhost:11434 by default).

    No API key required — Ollama runs entirely locally.
    Override the base URL with PD_OLLAMA_BASE_URL or in provider.extra.base_url.

    Requires: pip install 'promptdiff[ollama]' AND a running Ollama instance.
    """

    provider_name = "ollama"

    def _base_url(self, config: ProviderConfig) -> str:
        return str(
            config.extra.get("base_url", get_settings().ollama_base_url)
        ).rstrip("/")

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        config: ProviderConfig,
        system: str | None,
    ) -> dict[str, Any]:
        all_messages: list[dict[str, str]] = []
        if system:
            all_messages.append({"role": "system", "content": system})
        all_messages.extend(messages)

        return {
            "model": config.model,
            "messages": all_messages,
            "stream": False,
            "options": {
                "temperature": config.temperature,
                "num_predict": config.max_tokens,
                "top_p": config.top_p,
            },
        }

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        reraise=True,
    )
    async def complete(
        self,
        messages: list[dict[str, str]],
        config: ProviderConfig,
        system: str | None = None,
    ) -> CompletionResponse:
        base_url = self._base_url(config)
        payload = self._build_payload(messages, config, system)

        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        text = data.get("message", {}).get("content", "")
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)

        return CompletionResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=config.model,
            raw=data,
        )

    async def health_check(self) -> bool:
        try:
            base_url = get_settings().ollama_base_url
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{base_url}/api/tags")
                return resp.status_code == _HTTP_OK
        except Exception:
            return False
