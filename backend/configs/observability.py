from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.configs.constants import ENV_PATH


class LangSmithSettings(BaseSettings):
    """Reads diagnostics configuration without mutating the SDK environment."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    wp2_langsmith_enabled: bool = False
    wp2_langsmith_sample_rate: float = Field(default=0.05, ge=0, le=1)
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_project: str = ""
