import os
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.configs.constants import ENV_PATH
from backend.configs.enums import LLMProviderType, ModelRoleType


class BaseLLMSettings(BaseSettings):
    """Base settings for language model configurations.

    Provides common configuration options for all language model services.
    """

    model_name: str
    role: ModelRoleType
    provider: LLMProviderType = LLMProviderType.ollama
    temperature: float = 0.0
    prompt_version: str | dict = "v1"
    tokenizer_model_name: str | None = (
        None  # To use when tokenization needed before the generation
    )

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def model_config_with_prefix(cls, prefix: str) -> SettingsConfigDict:
        return SettingsConfigDict(**cls.model_config) | {"env_prefix": prefix}

    def ollama_chat_params(self) -> dict[str, Any]:
        params = self.model_dump(
            include={
                "temperature",
                "top_k",
                "top_p",
                "num_predict",
                "base_url",
                "num_ctx",
            }
        )
        if "reasoning" in self.model_fields_set:
            params["reasoning"] = self.reasoning
        return params

    def vllm_chat_params(self) -> dict[str, Any]:
        return self.model_dump(include={"temperature", "top_p", "max_tokens"})

    def openai_chat_params(self) -> dict[str, Any]:
        return self.model_dump(
            include={"temperature", "top_p", "max_tokens", "base_url"}
        )

    def openrouter_chat_params(self) -> dict[str, Any]:
        """Converts application timeout seconds to the OpenRouter adapter's milliseconds."""
        params = self.model_dump(
            include={"temperature", "top_p", "max_tokens", "reasoning"},
            exclude_none=True,
        )
        params["request_timeout"] = int(self.request_timeout * 1000)
        return params

    def gemini_chat_params(self) -> dict[str, Any]:
        return self.model_dump(include={"temperature"})

    def graph_index_ollama_params(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            **self.model_dump(include={"temperature", "top_k", "top_p", "base_url"}),
        }


class OpenAISettings(BaseLLMSettings):
    """Configuration settings for OpenAI models.

    Extends base LLM settings with OpenAI-specific configurations.
    """

    model_config = BaseLLMSettings.model_config_with_prefix("OPENAI_")
    api_key: SecretStr | None = None
    top_p: float = 0.5
    max_tokens: int = 128
    base_url: str = ""


GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_CONTROL_PARAMS = {
    ModelRoleType.orchestrator: (0.5, 2048),
    ModelRoleType.retriever: (0.3, 512),
}


class GroqControlSettings(OpenAISettings):
    """Explicit direct Groq binding for the two WP4 control roles."""

    provider: LLMProviderType = LLMProviderType.groq
    model_name: str = GROQ_MODEL
    base_url: str = GROQ_BASE_URL
    reasoning_effort: str = "low"
    request_timeout: float = 120.0


class OllamaSettings(BaseLLMSettings):
    """Configuration settings for Ollama models.

    Extends base LLM settings with Ollama-specific configurations.
    """

    model_config = BaseLLMSettings.model_config_with_prefix("OLLAMA_")
    api_key: SecretStr | None = None
    reasoning: bool = False
    num_ctx: int = 2048
    top_k: int = 40
    top_p: float = 0.5
    num_predict: int = 128
    request_timeout: float = 600.0
    keep_alive: str | float | None = "30s"
    base_url: str = "https://ollama.com"


class CohereSettings(BaseLLMSettings):
    """Configuration for Cohere models."""

    model_config = BaseLLMSettings.model_config_with_prefix("COHERE_")
    api_key: SecretStr | None = None
    top_n: int


class OpenRouterSettings(BaseLLMSettings):
    """Configuration settings for OpenRouter models.

    Extends base LLM settings with OpenRouter-specific configurations.
    """

    model_config = BaseLLMSettings.model_config_with_prefix("OPENROUTER_")
    provider: LLMProviderType = LLMProviderType.openrouter
    reasoning: dict[str, Any] | None = None
    api_key: SecretStr | None = None
    top_p: float = 0.5
    max_tokens: int = 128
    base_url: str = ""
    request_timeout: float = 600.0


# Settings for the models that run locally (downloaded from huggingface hub etc.)
class LocalModelSettings(BaseSettings):
    """Configuration for locally hosted models.

    Contains settings for models that are run locally rather than through an API.
    """

    role: ModelRoleType
    model_path: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str | None = None

    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @classmethod
    def model_config_with_prefix(cls, prefix: str) -> SettingsConfigDict:
        return SettingsConfigDict(**cls.model_config) | {"env_prefix": prefix}


class EmbedderSettings(LocalModelSettings):
    model_config = LocalModelSettings.model_config_with_prefix("EMBEDDER_")
    role: ModelRoleType = ModelRoleType.embedder
    embedding_dim: int | None = 384


class RerankerSettings(LocalModelSettings):
    """Configuration for locally hosted reranker models."""

    model_config = LocalModelSettings.model_config_with_prefix("RERANKER_")
    role: ModelRoleType = ModelRoleType.reranker
    model_path: str = "models/Qwen3-Reranker-0.6B"
    batch_size: int = 8
    top_n: int = 12
    local_files_only: bool = True
    trust_remote_code: bool = True
    choice_batch_size: int = 8
    base_url: str = "http://localhost:11434"
    request_timeout: float = 60.0

    def sentence_transformer_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_path,
            **self.model_dump(
                include={
                    "top_n",
                    "batch_size",
                    "device",
                    "local_files_only",
                    "trust_remote_code",
                }
            ),
        }

    def ollama_llm_rerank_params(self) -> dict[str, Any]:
        return {
            "model": self.model_path,
            **self.model_dump(
                include={"base_url", "request_timeout", "choice_batch_size", "top_n"}
            ),
        }


class ResearcherModelSettings(BaseSettings):
    """Configuration settings for the Researcher agent.

    Holds separate provider settings for tool calling and structured synthesis.
    The default pipeline uses OpenRouter automatic routing for both stages.
    """

    # vLLM self-hosted alternative: Qwen3.5-9B (provider=vllm, base_url=VLLM_ROUTING_URL)
    # with_tools: BaseLLMSettings = OllamaSettings(
    #     role=ModelRoleType.researcher,
    #     model_name="nemotron-3-super:cloud",
    #     temperature=0.0,
    #     num_ctx=8192,
    #     top_k=20,
    #     top_p=0.3,
    #     num_predict=1024,
    #     request_timeout=120.0,
    # )
    with_tools: BaseLLMSettings = OpenRouterSettings(
        role=ModelRoleType.researcher,
        model_name="openrouter/free",
        temperature=0.0,
        top_p=0.3,
        max_tokens=1024,
        request_timeout=120.0,
        provider=LLMProviderType.openrouter,
    )
    # vLLM self-hosted alternative: Qwen3.5-9B (same instance as with_tools)
    # structured: BaseLLMSettings = OllamaSettings(
    #     role=ModelRoleType.researcher,
    #     model_name="nemotron-3-super:cloud",
    #     temperature=0.0,
    #     num_ctx=8192,
    #     top_k=50,
    #     top_p=1.0,
    #     num_predict=4096,
    #     request_timeout=120.0,
    # )
    structured: BaseLLMSettings = OpenRouterSettings(
        role=ModelRoleType.researcher,
        model_name="openrouter/free",
        temperature=0.0,
        max_tokens=4096,
        request_timeout=120.0,
        provider=LLMProviderType.openrouter,
    )
    prompt_version: str = "v6"


class ModelSettings(BaseSettings):
    """Aggregates model configuration settings.

    Centralized configuration for all model-related settings.
    """

    embedder: EmbedderSettings | BaseLLMSettings = Field(
        default_factory=EmbedderSettings
    )

    # vLLM self-hosted alternative: Qwen/Qwen3.5-9B on port 8001, provider=LLMProviderType.vllm, base_url="http://<VLLM_HOST>:8001/v1"
    # orchestrator: LocalModelSettings | BaseLLMSettings = OllamaSettings(
    #     role=ModelRoleType.orchestrator,
    #     model_name="nemotron-3-super:cloud",
    #     tokenizer_model_name="Qwen/Qwen3.5-9B",
    #     temperature=0.0,
    #     top_k=10,
    #     top_p=1.0,
    #     num_predict=2048,
    #     request_timeout=120.0,
    #     prompt_version={"graph_index": "v2", "routing": "v6"},
    # )
    orchestrator: LocalModelSettings | BaseLLMSettings = OpenRouterSettings(
        role=ModelRoleType.orchestrator,
        model_name="openrouter/free",
        tokenizer_model_name="Qwen/Qwen3.5-9B",
        temperature=0.0,
        max_tokens=2048,
        request_timeout=120.0,
        prompt_version={"graph_index": "v2", "routing": "v6"},
        provider=LLMProviderType.openrouter,
    )
    # vLLM self-hosted alternative: Qwen/Qwen3.5-9B (same instance as orchestrator)
    # retriever: LocalModelSettings | BaseLLMSettings = OllamaSettings(
    #     role=ModelRoleType.retriever,
    #     model_name="nemotron-3-super:cloud",
    #     temperature=0.0,
    #     num_ctx=8192,
    #     top_k=20,
    #     top_p=0.3,
    #     num_predict=512,
    #     request_timeout=120.0,
    #     prompt_version="v7",
    # )
    retriever: LocalModelSettings | BaseLLMSettings = OpenRouterSettings(
        role=ModelRoleType.retriever,
        model_name="openrouter/free",
        temperature=0.0,
        top_p=0.3,
        max_tokens=512,
        request_timeout=120.0,
        prompt_version="v7",
        provider=LLMProviderType.openrouter,
    )
    researcher: ResearcherModelSettings = ResearcherModelSettings()

    # vLLM self-hosted alternative: Qwen/Qwen3.5-27B (Q4) on port 8002, provider=LLMProviderType.vllm, base_url="http://<VLLM_HOST>:8002/v1"
    # analyst: LocalModelSettings | BaseLLMSettings = OllamaSettings(
    #     role=ModelRoleType.analyst,
    #     model_name="nemotron-3-super:cloud",
    #     temperature=0.1,
    #     num_ctx=32768,
    #     top_k=20,
    #     top_p=0.8,
    #     num_predict=8192,
    #     reasoning=False,
    #     request_timeout=120.0,
    #     prompt_version="v6",
    # )
    analyst: LocalModelSettings | BaseLLMSettings = OpenRouterSettings(
        role=ModelRoleType.analyst,
        model_name="openrouter/free",
        temperature=0.1,
        top_p=0.8,
        max_tokens=8192,
        reasoning={"effort": "low"},
        request_timeout=120.0,
        prompt_version="v6",
        provider=LLMProviderType.openrouter,
    )
    # vLLM self-hosted alternative: Qwen/Qwen3.5-27B (same instance as analyst)
    # mentor: LocalModelSettings | BaseLLMSettings = OllamaSettings(
    #     role=ModelRoleType.mentor,
    #     model_name="nemotron-3-super:cloud",
    #     temperature=0.7,
    #     num_ctx=8192,
    #     top_k=40,
    #     top_p=0.8,
    #     num_predict=4096,
    #     reasoning=True,
    #     request_timeout=120.0,
    #     prompt_version="v4",
    # )
    mentor: LocalModelSettings | BaseLLMSettings = OpenRouterSettings(
        role=ModelRoleType.mentor,
        model_name="openrouter/free",
        temperature=0.7,
        top_p=0.8,
        max_tokens=4096,
        reasoning={"effort": "low"},
        request_timeout=120.0,
        prompt_version="v4",
        provider=LLMProviderType.openrouter,
    )

    reranker: RerankerSettings | CohereSettings | BaseLLMSettings = Field(
        default_factory=RerankerSettings
    )


def _ollama_models() -> ModelSettings:
    """OpenRouter pipeline selected by the legacy ``ollama`` compatibility alias."""
    return ModelSettings()


def _vllm_models() -> ModelSettings:
    """vLLM Cloud Run GPU pipeline."""
    routing_url = os.environ["VLLM_ROUTING_URL"]
    generation_url = os.environ.get("VLLM_GENERATION_URL")
    vllm_model_path = os.environ.get("VLLM_MODEL_PATH")
    return ModelSettings(
        orchestrator=OpenAISettings(
            role=ModelRoleType.orchestrator,
            provider=LLMProviderType.vllm,
            model_name=vllm_model_path,
            base_url=routing_url,
            temperature=0.0,
            max_tokens=2048,
            prompt_version={"graph_index": "v2", "routing": "v6"},
        ),
        retriever=OpenAISettings(
            role=ModelRoleType.retriever,
            provider=LLMProviderType.vllm,
            model_name=vllm_model_path,
            base_url=routing_url,
            temperature=0.0,
            max_tokens=512,
            prompt_version="v7",
        ),
        researcher=ResearcherModelSettings(
            with_tools=OpenAISettings(
                role=ModelRoleType.researcher,
                provider=LLMProviderType.vllm,
                model_name=vllm_model_path,
                base_url=routing_url,
                temperature=0.0,
                max_tokens=1024,
            ),
            structured=OpenAISettings(
                role=ModelRoleType.researcher,
                provider=LLMProviderType.vllm,
                model_name=vllm_model_path,
                base_url=routing_url,
                temperature=0.0,
                max_tokens=4096,
            ),
        ),
        analyst=OpenAISettings(
            role=ModelRoleType.analyst,
            provider=LLMProviderType.vllm,
            model_name=vllm_model_path,
            base_url=generation_url,
            temperature=0.15,
            max_tokens=8192,
            prompt_version="v4",
        ),
        mentor=OpenAISettings(
            role=ModelRoleType.mentor,
            provider=LLMProviderType.vllm,
            model_name=vllm_model_path,
            base_url=generation_url,
            temperature=0.7,
            max_tokens=4096,
            prompt_version="v4",
        ),
    )


_PIPELINES = {"ollama": _ollama_models, "vllm": _vllm_models}


def get_model_settings() -> ModelSettings:
    """Returns ModelSettings for the active LLM pipeline.

    Reads LLM_PIPELINE (default: 'ollama'). The 'ollama' selector is a
    compatibility alias for the OpenRouter pipeline; 'vllm' selects vLLM.
    """
    pipeline = os.environ.get("LLM_PIPELINE", "ollama")
    if pipeline not in _PIPELINES:
        raise ValueError(
            f"Unknown LLM_PIPELINE '{pipeline}'. Must be one of: {list(_PIPELINES)}"
        )
    return _PIPELINES[pipeline]()


def with_groq_control_roles(
    reference: ModelSettings, api_key: SecretStr
) -> ModelSettings:
    """Select the joint Groq controls on an explicitly prepared reference composition."""
    return reference.model_copy(
        update={
            role.name: GroqControlSettings(
                _env_file=None,
                role=role,
                api_key=api_key,
                top_p=top_p,
                max_tokens=cap,
                prompt_version=getattr(reference, role.name).prompt_version,
            )
            for role, (top_p, cap) in GROQ_CONTROL_PARAMS.items()
        }
    )
