"""Google Gemini provider."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from promptdiff.config import get_settings
from promptdiff.providers.base import BaseProvider, CompletionResponse

if TYPE_CHECKING:
    from promptdiff.models.suite import ProviderConfig

_HTTP_OK = 200

_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(BaseProvider):
    """
    Calls the Google Gemini generateContent API.

    Requires: pip install 'promptdiff[gemini]'
    Env var:  GOOGLE_API_KEY or PD_GOOGLE_API_KEY
    """

    provider_name = "gemini"

    def _get_api_key(self, config: ProviderConfig) -> str:
        key = config.extra.get("api_key") or get_settings().google_api_key
        if not key:
            raise OSError(
                "Google API key not found. Set GOOGLE_API_KEY or PD_GOOGLE_API_KEY."
            )
        return key

    def _convert_messages(
        self,
        messages: list[dict[str, str]],
        system: str | None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Convert OpenAI-style messages to Gemini contents format."""
        contents: list[dict[str, Any]] = []
        system_instruction: str | None = system

        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_instruction = msg["content"]
                continue
            gemini_role = "user" if role == "user" else "model"
            contents.append({
                "role": gemini_role,
                "parts": [{"text": msg["content"]}],
            })
        return contents, system_instruction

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
        contents, system_instruction = self._convert_messages(messages, system)

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": config.temperature,
                "maxOutputTokens": config.max_tokens,
                "topP": config.top_p,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        url = f"{_BASE_URL}/models/{config.model}:generateContent"

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, json=payload, params={"key": api_key})
            resp.raise_for_status()
            data = resp.json()

        candidate = data["candidates"][0]
        text = "".join(
            p.get("text", "")
            for p in candidate.get("content", {}).get("parts", [])
        )
        usage = data.get("usageMetadata", {})

        return CompletionResponse(
            text=text,
            prompt_tokens=usage.get("promptTokenCount", 0),
            completion_tokens=usage.get("candidatesTokenCount", 0),
            model=config.model,
            raw=data,
        )

    async def health_check(self) -> bool:
        settings = get_settings()
        if not settings.google_api_key:
            return False
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    f"{_BASE_URL}/models",
                    params={"key": settings.google_api_key},
                )
                return resp.status_code == _HTTP_OK
        except Exception:
            return False
