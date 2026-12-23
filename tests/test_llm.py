from unittest.mock import Mock

import httpx
import pytest
from groq import RateLimitError
from langchain_core.runnables import RunnableLambda

from agentgate.config import Settings
from agentgate.llm.factory import create_llm


def test_missing_groq_key():
    config = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key="",
        groq_model="test-model",
    )

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        create_llm(config)


def test_missing_groq_model():
    config = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key="dummy-key",
        groq_model="",
    )

    with pytest.raises(ValueError, match="GROQ_MODEL"):
        create_llm(config)


def test_missing_gemini_key():
    config = Settings(
        _env_file=None,
        llm_provider="gemini",
        google_api_key="",
        gemini_model="test-model",
    )

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        create_llm(config)


def test_missing_gemini_model():
    config = Settings(
        _env_file=None,
        llm_provider="gemini",
        google_api_key="dummy-key",
        gemini_model="",
    )

    with pytest.raises(ValueError, match="GEMINI_MODEL"):
        create_llm(config)


def rate_limit_error():
    response = httpx.Response(
        429,
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
    )

    return RateLimitError(
        "Simulated rate limit.",
        response=response,
        body=None,
    )


def test_groq_falls_back_to_gemini_for_tool_and_structured_calls(
    monkeypatch,
):
    primary = Mock()
    fallback = Mock()

    def hit_rate_limit(_):
        raise rate_limit_error()

    primary.bind_tools.return_value = RunnableLambda(hit_rate_limit)
    fallback.bind_tools.return_value = RunnableLambda(
        lambda _: "gemini tool response"
    )
    primary.with_structured_output.return_value = RunnableLambda(
        hit_rate_limit
    )
    fallback.with_structured_output.return_value = RunnableLambda(
        lambda _: {"result": "gemini structured response"}
    )

    monkeypatch.setattr(
        "agentgate.llm.factory.ChatGroq",
        lambda **_: primary,
    )
    monkeypatch.setattr(
        "agentgate.llm.factory.ChatGoogleGenerativeAI",
        lambda **_: fallback,
    )

    llm = create_llm(
        Settings(
            _env_file=None,
            llm_provider="groq",
            groq_api_key="groq-key",
            groq_model="groq-model",
            google_api_key="google-key",
            gemini_model="gemini-model",
        )
    )

    assert (
        llm.bind_tools([]).invoke("prompt")
        == "gemini tool response"
    )
    assert llm.with_structured_output(dict).invoke("prompt") == {
        "result": "gemini structured response"
    }


def test_groq_does_not_fall_back_for_non_rate_limit_errors(
    monkeypatch,
):
    fallback_calls = []
    primary = Mock()
    fallback = Mock()

    def fail_primary(_):
        raise ValueError("Invalid request.")

    primary.bind_tools.return_value = RunnableLambda(fail_primary)
    fallback.bind_tools.return_value = RunnableLambda(
        lambda value: fallback_calls.append(value)
    )

    monkeypatch.setattr(
        "agentgate.llm.factory.ChatGroq",
        lambda **_: primary,
    )
    monkeypatch.setattr(
        "agentgate.llm.factory.ChatGoogleGenerativeAI",
        lambda **_: fallback,
    )

    llm = create_llm(
        Settings(
            _env_file=None,
            llm_provider="groq",
            groq_api_key="groq-key",
            groq_model="groq-model",
            google_api_key="google-key",
            gemini_model="gemini-model",
        )
    )

    with pytest.raises(ValueError, match="Invalid request"):
        llm.bind_tools([]).invoke("prompt")

    assert fallback_calls == []


def test_groq_without_gemini_configuration_stays_groq(monkeypatch):
    primary = Mock()

    monkeypatch.setattr(
        "agentgate.llm.factory.ChatGroq",
        lambda **_: primary,
    )

    llm = create_llm(
        Settings(
            _env_file=None,
            llm_provider="groq",
            groq_api_key="groq-key",
            groq_model="groq-model",
        )
    )

    assert llm is primary