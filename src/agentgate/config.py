from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "AgentGate"
    app_env: Literal["development", "testing", "production"] = "development"

    # LLM configuration
    llm_provider: Literal["groq", "gemini"] = "groq"

    groq_api_key: SecretStr | None = None
    groq_model: str = ""

    google_api_key: SecretStr | None = None
    gemini_model: str = ""

    # Database
    database_path: Path = Path("data/agentgate.db")

    # Logging
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_database_path(self) -> Path:
        return ROOT_DIR / self.database_path


settings = Settings()