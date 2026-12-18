import pytest
from pydantic import ValidationError

from agentgate.config import Settings


def test_default_configuration():
    config = Settings(
        _env_file=None,
        app_name="AgentGate",
        llm_provider="groq",
    )

    assert config.app_name == "AgentGate"
    assert config.llm_provider == "groq"


def test_invalid_provider():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            llm_provider="unsupported",
        )


def test_api_key_is_masked():
    config = Settings(
        _env_file=None,
        groq_api_key="dummy-test-key",
    )

    assert "dummy-test-key" not in repr(config)


def test_database_path_resolution():
    config = Settings(
        _env_file=None,
        database_path="data/test.db",
    )

    assert config.resolved_database_path.is_absolute()