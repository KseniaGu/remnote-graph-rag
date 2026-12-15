import asyncio
from typing import Any

import google.auth.transport.requests
import google.oauth2.id_token
import httpx
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter
from ollama._types import ResponseError
from openai import APIError as OpenAIAPIError

try:
    from google.genai.errors import APIError as GoogleAPIError
except ImportError:
    GoogleAPIError = Exception  # type: ignore[assignment,misc]

from backend.configs.constants import MAX_RETRIES, WORKFLOW_LOGGING
from backend.configs.enums import LLMProviderType
from backend.utils.chat_limits import (
    EvaluationBudgetUnavailable,
    current_evaluation_budget,
)
from backend.utils.common_funcs import get_logger

logger = get_logger(WORKFLOW_LOGGING)


class _FixedOpenRouter(ChatOpenRouter):
    """Keep the evaluation provider restriction on structured and tool bindings."""

    def bind(self, **kwargs):
        if "provider" in kwargs:
            kwargs["provider"] = {
                **(kwargs["provider"] or {}),
                **self.openrouter_provider,
            }
        return super().bind(**kwargs)


# Sidecar is too much, let it be simple approach for now
class GoogleAuthAsyncClient(httpx.AsyncClient):
    def __init__(self, target_audience: str, **kwargs):
        super().__init__(**kwargs)
        self.target_audience = target_audience
        self.auth_req = google.auth.transport.requests.Request()

    async def send(self, request: httpx.Request, **kwargs):
        token = await asyncio.to_thread(
            google.oauth2.id_token.fetch_id_token, self.auth_req, self.target_audience
        )
        request.headers["Authorization"] = f"Bearer {token}"
        return await super().send(request, **kwargs)


class AgentsFactory:
    """Factory class for creating and configuring LLM agents for any supported provider."""

    @classmethod
    def get_llm_by_role(cls, model_settings: Any) -> Any:
        """Creates an LLM instance configured for a specific role and provider.

        Dispatches to the appropriate LangChain chat model based on model's provider:

        Args:
            model_settings: Model configuration settings including model name, API key,
                base_url, temperature, and other provider-specific parameters.

        Returns:
            Configured LangChain chat model instance.
        """
        provider = getattr(model_settings, "provider", LLMProviderType.ollama)
        api_key = (
            model_settings.api_key.get_secret_value()
            if model_settings.api_key
            else None
        )

        evaluation_budget = current_evaluation_budget()
        qualification_clients = getattr(
            evaluation_budget, "qualification_clients", None
        )
        if provider == LLMProviderType.groq:
            if qualification_clients is None:
                raise EvaluationBudgetUnavailable(
                    "Groq requires the joint application guard"
                )
            sync_client, async_client = qualification_clients(model_settings, api_key)
            return ChatOpenAI(
                model=model_settings.model_name,
                api_key=api_key,
                reasoning_effort=model_settings.reasoning_effort,
                timeout=model_settings.request_timeout,
                use_responses_api=False,
                disable_streaming=True,
                max_retries=0,
                cache=False,
                http_client=sync_client,
                http_async_client=async_client,
                **model_settings.openai_chat_params(),
            )
        if evaluation_budget is not None:
            if provider != LLMProviderType.openrouter:
                raise EvaluationBudgetUnavailable(
                    "evaluation transport is only verified for OpenRouter"
                )
            if model_settings.model_name != evaluation_budget.quota["model"]:
                raise EvaluationBudgetUnavailable(
                    "evaluation model differs from quota observation"
                )
            from openrouter import OpenRouter

            # max_retries=0 alone leaves the SDK's default retry policy active.
            # Explicit None disables it; transports also disallow retries/redirects.
            if qualification_clients is not None:
                sync_client, async_client = qualification_clients(
                    model_settings, api_key
                )
            else:
                sync_client = httpx.Client(
                    transport=httpx.HTTPTransport(retries=0), follow_redirects=False
                )
                try:
                    async_client = httpx.AsyncClient(
                        transport=httpx.AsyncHTTPTransport(retries=0),
                        follow_redirects=False,
                    )
                except BaseException:
                    sync_client.close()
                    raise
                evaluation_budget.register_clients(sync_client, async_client)
            client = OpenRouter(
                api_key=api_key,
                retry_config=None,
                timeout_ms=int(model_settings.request_timeout * 1000),
                client=sync_client,
                async_client=async_client,
            )
            selected_provider = getattr(evaluation_budget, "fixed_provider", None)
            adapter, route = ChatOpenRouter, {}
            if selected_provider:
                adapter = _FixedOpenRouter
                route = {
                    "openrouter_provider": {
                        "only": [selected_provider],
                        "allow_fallbacks": False,
                    }
                }
            return adapter(
                model=model_settings.model_name,
                api_key=api_key,
                client=client,
                max_retries=0,
                **route,
                **model_settings.openrouter_chat_params(),
            )

        if provider == LLMProviderType.ollama:
            client_kwargs: dict[str, Any] = {"timeout": model_settings.request_timeout}
            if api_key:
                client_kwargs["headers"] = {"Authorization": f"Bearer {api_key}"}
            return ChatOllama(
                model=model_settings.model_name,
                client_kwargs=client_kwargs,
                async_client_kwargs=client_kwargs,
                **model_settings.ollama_chat_params(),
            )

        if provider == LLMProviderType.vllm:
            async_auth_client = GoogleAuthAsyncClient(
                target_audience=model_settings.base_url
            )
            return ChatOpenAI(
                model=model_settings.model_name,
                api_key=api_key or "EMPTY",
                base_url=f"{model_settings.base_url}/v1",
                http_async_client=async_auth_client,
                **model_settings.vllm_chat_params(),
            )

        if provider == LLMProviderType.openai:
            return ChatOpenAI(
                model=model_settings.model_name,
                api_key=api_key,
                **model_settings.openai_chat_params(),
            )

        if provider == LLMProviderType.openrouter:
            return ChatOpenRouter(
                model=model_settings.model_name,
                api_key=api_key,
                **model_settings.openrouter_chat_params(),
            )

        if provider == LLMProviderType.gemini:
            return ChatGoogleGenerativeAI(
                model=model_settings.model_name,
                google_api_key=api_key,
                **model_settings.gemini_chat_params(),
            )

        raise ValueError(f"Unsupported LLM provider: {provider}")

    @classmethod
    def add_retry(
        cls, runnable: Any, provider: LLMProviderType = LLMProviderType.ollama
    ) -> Any:
        """Applies retry logic to a runnable, scoped to provider-specific transient errors.

        Args:
            runnable: Runnable object to add retry logic to.
            provider: LLM provider type, used to select which exception types to retry on.

        Returns:
            Runnable with retry logic applied.
        """
        _retry_exceptions: dict[LLMProviderType, tuple] = {
            LLMProviderType.ollama: (ResponseError,),
            LLMProviderType.vllm: (OpenAIAPIError,),
            LLMProviderType.openai: (OpenAIAPIError,),
            LLMProviderType.gemini: (GoogleAPIError,),
        }
        retry_on = _retry_exceptions.get(provider, (Exception,))
        return runnable.with_retry(
            retry_if_exception_type=retry_on,
            wait_exponential_jitter=True,
            stop_after_attempt=MAX_RETRIES,
        )
