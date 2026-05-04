"""Abstract provider base class, response model, and provider registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel

if TYPE_CHECKING:
    from promptdiff.models.suite import ProviderConfig


class CompletionResponse(BaseModel):
    """Normalised response returned by every provider."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    raw: dict[str, Any] = {}


class BaseProvider(ABC):
    """
    All LLM providers must subclass this.

    Providers are registered in ProviderRegistry by their ``provider_name``.
    """

    provider_name: str

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        config: ProviderConfig,
        system: str | None = None,
    ) -> CompletionResponse:
        """
        Send a chat completion request and return a normalised response.

        Args:
            messages:  List of ``{"role": ..., "content": ...}`` dicts.
            config:    ProviderConfig containing model, temperature, etc.
            system:    Optional system prompt (prepended automatically for
                       providers that don't support a native system field).
        """

    async def health_check(self) -> bool:
        """Return True if the provider is reachable. Used by `promptdiff doctor`."""
        return True


class ProviderRegistry:
    """
    Maps provider name strings → provider instances (singleton per name).

    Built-in providers are registered lazily on the first call to ``get()``
    to avoid circular imports at module load time.
    """

    _registry: ClassVar[dict[str, BaseProvider]] = {}
    _bootstrapped: ClassVar[bool] = False

    @classmethod
    def _bootstrap(cls) -> None:
        """Register all built-in providers on first use (lazy, avoids circular imports)."""
        if cls._bootstrapped:
            return
        cls._bootstrapped = True
        # Local imports intentional — deferred to break the import cycle between
        # providers/base.py ← providers/*.py ← providers/base.py
        from promptdiff.providers.anthropic_provider import AnthropicProvider
        from promptdiff.providers.gemini_provider import GeminiProvider
        from promptdiff.providers.ollama_provider import OllamaProvider
        from promptdiff.providers.openai_provider import OpenAIProvider

        for p in [OpenAIProvider(), AnthropicProvider(), GeminiProvider(), OllamaProvider()]:
            cls._registry[p.provider_name] = p

    @classmethod
    def register(cls, provider: BaseProvider) -> None:
        cls._registry[provider.provider_name] = provider

    @classmethod
    def get(cls, name: str) -> BaseProvider:
        cls._bootstrap()
        if name not in cls._registry:
            raise KeyError(
                f"No provider registered for '{name}'. "
                f"Available: {list(cls._registry)}. "
                f"Did you install the required extra? e.g. pip install 'promptdiff[{name}]'"
            )
        return cls._registry[name]

    @classmethod
    def available(cls) -> list[str]:
        cls._bootstrap()
        return list(cls._registry.keys())
