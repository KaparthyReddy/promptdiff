"""Anthropic provider (Claude 3.x and above)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from promptdiff.config import get_settings
from promptdiff.providers.base import BaseProvider, CompletionResponse

if TYPE_CHECKING:
    from promptdiff.models.suite import ProviderConfig

_HTTP_OK = 200

_BASE_URL = "https://api.anthropic.com/v1"
_ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(BaseProvider):
    """
    Calls the Anthropic Messages API.

    Requires: pip install 'promptdiff[anthropic]'
    Env var:  ANTHROPIC_API_KEY or PD_ANTHROPIC_API_KEY
    """

    provider_name = "anthropic"

    def _get_api_key(self, config: ProviderConfig) -> str:
        key = config.extra.get("api_key") or get_settings().anthropic_api_key
        if not key:
            raise OSError(
                "Anthropic API key not found. Set ANTHROPIC_API_KEY or PD_ANTHROPIC_API_KEY."
            )
        return key

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        config: ProviderConfig,
        system: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": config.model,
            "messages": messages,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
        }
        if system:
            payload["system"] = system
        payload.update({k: v for k, v in config.extra.items() if k != "api_key"})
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
                f"{_BASE_URL}/messages",
                json=payload,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": _ANTHROPIC_VERSION,
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage = data.get("usage", {})

        return CompletionResponse(
            text=text,
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            model=data.get("model", config.model),
            raw=data,
        )

    async def health_check(self) -> bool:
        settings = get_settings()
        if not settings.anthropic_api_key:
            return False
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    f"{_BASE_URL}/models",
                    headers={
                        "x-api-key": settings.anthropic_api_key,
                        "anthropic-version": _ANTHROPIC_VERSION,
                    },
                )
                return resp.status_code == _HTTP_OK
        except Exception:
            return False
