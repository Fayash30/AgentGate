import pytest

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