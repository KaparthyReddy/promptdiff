"""OpenAI provider (supports GPT-4o, GPT-4, GPT-3.5, etc.)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from promptdiff.config import get_settings
from promptdiff.providers.base import BaseProvider, CompletionResponse

if TYPE_CHECKING:
    from promptdiff.models.suite import ProviderConfig

_HTTP_OK = 200

_BASE_URL = "https://api.openai.com/v1"


class OpenAIProvider(BaseProvider):
    """
    Calls the OpenAI Chat Completions API.

    Requires: pip install 'promptdiff[openai]'
    Env var:  OPENAI_API_KEY or PD_OPENAI_API_KEY
    """

    provider_name = "openai"

    def _get_api_key(self, config: ProviderConfig) -> str:
        key = config.extra.get("api_key") or get_settings().openai_api_key
        if not key:
            raise OSError(
                "OpenAI API key not found. Set OPENAI_API_KEY or PD_OPENAI_API_KEY."
            )
        return key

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

        payload: dict[str, Any] = {
            "model": config.model,
            "messages": all_messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "top_p": config.top_p,
        }
        payload.update(config.extra)
        payload.pop("api_key", None)  # never send to API
        return payload

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.HTTPStatusError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def complete(
        self,
        messages: list[dict[str, str]],
        config: ProviderConfig,
        system: str | None = None,
    ) -> CompletionResponse:
        api_key = self._get_api_key(config)
        payload = self._build_payload(messages, config, system)

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{_BASE_URL}/chat/completions",
                json=payload,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]
        usage = data.get("usage", {})

        return CompletionResponse(
            text=choice["message"]["content"] or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            model=data.get("model", config.model),
            raw=data,
        )

    async def health_check(self) -> bool:
        settings = get_settings()
        if not settings.openai_api_key:
            return False
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    f"{_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                )
                return resp.status_code == _HTTP_OK
        except Exception:
            return False
