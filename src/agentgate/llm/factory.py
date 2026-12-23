import logging
from collections.abc import Callable
from typing import Any

from groq import RateLimitError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import (
    Runnable,
    RunnableConfig,
    RunnableLambda,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from agentgate.config import Settings, settings

logger = logging.getLogger(__name__)


class RateLimitFallbackChatModel:

    def __init__(
        self,
        primary: BaseChatModel,
        fallback: BaseChatModel,
    ):
        self.primary = primary
        self.fallback = fallback

    def bind_tools(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        return self._with_rate_limit_fallback(
            self.primary.bind_tools(*args, **kwargs),
            lambda: self.fallback.bind_tools(
                *args,
                **kwargs,
            ),
        )

    def with_structured_output(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        return self._with_rate_limit_fallback(
            self.primary.with_structured_output(
                *args,
                **kwargs,
            ),
            lambda: self.fallback.with_structured_output(
                *args,
                **kwargs,
            ),
        )

    @staticmethod
    def _with_rate_limit_fallback(
        primary: Runnable[Any, Any],
        fallback_factory: Callable[[], Runnable[Any, Any]],
    ) -> Runnable[Any, Any]:

        def invoke(
            value: Any,
            config: RunnableConfig | None = None,
            **kwargs: Any,
        ) -> Any:

            try:
                return primary.invoke(
                    value,
                    config=config,
                    **kwargs,
                )

            except RateLimitError:
                logger.warning(
                    "Groq rate limit reached; falling back to Gemini."
                )
                return fallback_factory().invoke(
                    value,
                    config=config,
                    **kwargs,
                )

        return RunnableLambda(invoke)


def _create_groq(config: Settings) -> BaseChatModel:

    if not config.groq_api_key or not config.groq_api_key.get_secret_value():
        raise ValueError("GROQ_API_KEY is required.")

    if not config.groq_model:
        raise ValueError("GROQ_MODEL is required.")

    return ChatGroq(
        model=config.groq_model,
        api_key=config.groq_api_key,
        temperature=0,
        max_retries=2,
        timeout=30,
    )


def _create_gemini(config: Settings) -> BaseChatModel:

    if (
        not config.google_api_key
        or not config.google_api_key.get_secret_value()
    ):
        raise ValueError("GOOGLE_API_KEY is required.")

    if not config.gemini_model.strip():
        raise ValueError("GEMINI_MODEL is required.")

    return ChatGoogleGenerativeAI(
        model=config.gemini_model,
        google_api_key=config.google_api_key,
        temperature=0,
        max_retries=2,
        timeout=30,
    )


def create_llm(
    config: Settings = settings,
) -> BaseChatModel | RateLimitFallbackChatModel:

    if config.llm_provider == "groq":

        primary = _create_groq(config)
        google_api_key = (
            config.google_api_key.get_secret_value().strip()
            if config.google_api_key
            else ""
        )

        if not google_api_key and not config.gemini_model.strip():
            return primary

        return RateLimitFallbackChatModel(
            primary=primary,
            fallback=_create_gemini(config),
        )

    if config.llm_provider == "gemini":

        return _create_gemini(config)

    raise ValueError(
        f"Unsupported provider: {config.llm_provider}"
    )