from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

from agentgate.config import Settings, settings


def create_llm(
    config: Settings = settings,
) -> BaseChatModel:

    if config.llm_provider == "groq":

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

    if config.llm_provider == "gemini":

        if not config.google_api_key or not config.google_api_key.get_secret_value():
            raise ValueError("GOOGLE_API_KEY is required.")

        if not config.gemini_model:
            raise ValueError("GEMINI_MODEL is required.")

        return ChatGoogleGenerativeAI(
            model=config.gemini_model,
            google_api_key=config.google_api_key,
            temperature=0,
            max_retries=2,
            timeout=30,
        )

    raise ValueError(
        f"Unsupported provider: {config.llm_provider}"
    )