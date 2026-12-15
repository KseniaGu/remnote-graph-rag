import asyncio
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.graph import END, START, StateGraph
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from pydantic import ValidationError
from pymongo import MongoClient
from tavily import TavilyClient

from backend.configs.constants import (
    DEFAULT_RECENT_MESSAGE_LIMIT,
    RETRIEVAL_BELOW_THRESHOLD,
    RETRIEVAL_NO_RESULTS,
    RETRIEVAL_TOPIC_MISMATCH,
    VISUALIZATION_EMPTY_CONTEXT,
    WORKFLOW_LOGGING,
)
from backend.configs.enums import LLMProviderType, ModelRoleType, PromptType
from backend.configs.models import ModelSettings
from backend.configs.paths import PathSettings
from backend.configs.search import KnowledgeGraphSearchSettings, TavilySettings
from backend.configs.storage import StorageSettings
from backend.knowledge_graph.indexer import KnowledgeGraphIndexer
from backend.knowledge_graph.storage import KnowledgeGraphStorage
from backend.utils.chat_errors import (
    AIRequestRejected,
    AIResponseInvalid,
    AIServiceCapacity,
    AIServiceConfiguration,
    AIServiceUnavailable,
    UserFacingChatError,
)
from backend.utils.chat_limits import (
    EvaluationBudgetExceeded,
    EvaluationBudgetUnavailable,
    get_chat_limit_service,
    get_current_chat_turn,
    is_transient_provider_error,
    provider_status_code,
)
from backend.utils.chat_metrics import metrics
from backend.utils.chat_observations import ProviderAttempt
from backend.utils.chat_tracing import TOOLS
from backend.utils.evaluation_transfer import redact, transfer_policy_active
from backend.utils.helpers import get_logger
from backend.utils.prompt_engine import PromptEngine
from backend.utils.session_memory import compress_text
from backend.workflows.agents.analyst_retrieval import AnalystRetrievalPipeline
from backend.workflows.agents.factory import AgentsFactory
from backend.workflows.agents.retrieval_access import RetrievalStoreAccess
from backend.workflows.agents.retrieval_diagnostics import retrieval_tool
from backend.workflows.agents.schemas import (
    ResearchResult,
    RetrievalLimitation,
    RoutingDecision,
    State,
)
from backend.workflows.agents.tools import (
    KnowledgeSearchInput,
    QueryListInput,
    deep_web_research,
    get_subgraphs_to_visualize,
    search_knowledge_base,
)
from backend.workflows.agents.visualizer_retrieval import VisualizerRetrievalPipeline
from backend.workflows.presentation import (
    GraphToolResult,
    ResponseEvidence,
    ResponseSource,
    validated_web_url,
)
from backend.workflows.turn_instructions import explicit_turn_instructions

logger = get_logger(WORKFLOW_LOGGING)


class LearnerWorkflow:
    """Multi-agent workflow for technical interview preparation and learning.

    Orchestrates multiple specialized agents (Orchestrator, Retriever, Researcher, Analyst,
    Mentor, Visualizer) to provide comprehensive learning support through knowledge base
    retrieval, web research, technical analysis, and interactive mentoring.
    """

    def __init__(
        self,
        models_settings: ModelSettings,
        path_settings: PathSettings,
        storage_settings: StorageSettings,
        tavily_settings: TavilySettings | None,
        kg_search_settings: KnowledgeGraphSearchSettings,
        *,
        document_store_loader=None,
        chat_limit_service=None,
        prepared_indexer=None,
        web_search_tool=None,
    ):
        """Initializes the learner workflow with all required settings.

        Args:
            models_settings: Configuration for all LLM models and agents.
            path_settings: File system paths for data and prompts.
            storage_settings: Storage backend configuration.
            tavily_settings: Web search API configuration.
            kg_search_settings: Knowledge graph search parameters.
        """
        self.models_settings = models_settings
        self.path_settings = path_settings
        self.storage_settings = storage_settings
        self.chat_limit_service = chat_limit_service or get_chat_limit_service()
        self.chat_limits_settings = self.chat_limit_service.settings

        self.workflow = StateGraph(State)

        self.prompt_engine = PromptEngine(self.path_settings.prompts_dir)
        self.search_engine = None
        if web_search_tool is None:
            if tavily_settings is None or tavily_settings.api_key is None:
                raise ValueError("production web search requires Tavily settings")
            self.search_engine = TavilyClient(
                api_key=tavily_settings.api_key.get_secret_value()
            )

        # Initialize knowledge graph, agents, and workflow nodes
        if prepared_indexer is None:
            self._init_graph(
                kg_search_settings, storage_settings, document_store_loader
            )
        else:
            self.knowledge_graph_indexer = prepared_indexer
        if web_search_tool is None:
            self._init_agents()
        else:
            self._init_agents(web_search_tool=web_search_tool)
        self._init_nodes()

    def _init_graph(
        self,
        kg_search_settings: KnowledgeGraphSearchSettings,
        storage_settings: StorageSettings,
        document_store_loader=None,
    ):
        """Initializes the knowledge graph indexer from prepared runtime storage.

        Runtime storage is load-only. Index construction, embedding backfill, and
        local-to-remote migration must be performed by the dedicated offline scripts.

        Args:
            kg_search_settings: Knowledge graph search configuration.
            storage_settings: Storage backend settings.
        """

        runtime_storage_backends = (
            storage_settings.document_storage,
            storage_settings.index_storage,
            storage_settings.vector_storage,
            storage_settings.property_graph_storage,
        )
        if any(
            getattr(backend, "init_from_local", False)
            for backend in runtime_storage_backends
        ) or getattr(storage_settings.vector_storage, "overwrite_index", False):
            raise RuntimeError(
                "Runtime retrieval storage must be load-only; disable "
                "init_from_local and vector-store overwrite settings."
            )

        def _create_embedder():
            return HuggingFaceEmbedding(
                self.models_settings.embedder.model_path,
                trust_remote_code=True,
                device=self.models_settings.embedder.device,
                embed_batch_size=10,
                local_files_only=True,
            )

        def _create_kg_storage():
            return KnowledgeGraphStorage(
                self.path_settings,
                storage_settings,
                embedding_dim=self.models_settings.embedder.embedding_dim,
                document_store_loader=document_store_loader,
            )

        with ThreadPoolExecutor(max_workers=3) as executor:
            embedder_future = executor.submit(_create_embedder)
            kg_storage_future = executor.submit(_create_kg_storage)
            embedder = embedder_future.result()
            kg_storage = kg_storage_future.result()
        logger.info("Knowledge graph storage initialized")

        self.knowledge_graph_indexer = KnowledgeGraphIndexer(
            kg_storage.storage_context,
            self.path_settings,
            kg_storage.storage_settings.document_storage.storage_type,
            kg_search_settings,
            embedder,
        )
        logger.info("Knowledge graph indexer initialized")

        # Runtime serving must never construct or repair retrieval storage.
        try:
            self.knowledge_graph_indexer.load_index()
        except ValueError as exc:
            raise RuntimeError(
                "Runtime retrieval storage is missing or invalid; build or migrate "
                "prepared storage before starting the application."
            ) from exc

    def _init_agents(self, *, web_search_tool=None):
        """Initializes all agent models and tools.

        Sets up:
        - Tools: knowledge base search, web research, graph visualization
        - Prompts: loads and configures prompts for each agent role
        - Models: initializes LLM instances with role-specific configurations

        Special handling for:
        - Researcher: creates two variants (with_tools, structured output)
        - Orchestrator: configured with structured output for routing decisions
        - Retriever: bound with KB search and visualization tools
        """
        # Initialize tools
        base_kb_search_tool = self._build_kb_search_tool()
        limit_service = (
            getattr(self, "chat_limit_service", None) or get_chat_limit_service()
        )
        if web_search_tool is None:
            web_search_tool = deep_web_research(self.search_engine, limit_service)
        visualizer_kb_search_tool = self._build_visualizer_tool()
        self.tools = {
            tool.name: tool
            for tool in (
                base_kb_search_tool,
                web_search_tool,
                visualizer_kb_search_tool,
            )
        }

        # Load prompts and initialize models for each agent role
        self.prompts = {}
        model_agents_iter = ModelRoleType.get_all_members(is_agent=True)

        for next_step_type in model_agents_iter:
            role_type = getattr(ModelRoleType, next_step_type)
            model_settings = getattr(self.models_settings, role_type.name)

            prompt_version = model_settings.prompt_version
            model_function = ""
            if role_type == ModelRoleType.orchestrator:
                prompt_version, model_function = prompt_version["routing"], "routing"

            # Load and store prompts for this agent
            prompt, system_prompt = self.prompt_engine.render(
                PromptType.learner_workflow,
                role_type,
                prompt_version,
                model_function=model_function,
            )
            self.prompts[role_type] = (prompt, system_prompt)

            # Initialize model agents with role-specific configurations
            if role_type == ModelRoleType.researcher:
                self.researcher_with_tools = AgentsFactory.get_llm_by_role(
                    model_settings.with_tools
                )
                self.researcher_structured = AgentsFactory.get_llm_by_role(
                    model_settings.structured
                )
                self.researcher_with_tools = self.researcher_with_tools.bind_tools(
                    [web_search_tool]
                )
                self.researcher_structured = (
                    self.researcher_structured.with_structured_output(ResearchResult)
                )
                continue
            else:
                model = AgentsFactory.get_llm_by_role(model_settings)

                # Configure role-specific model capabilities
                if role_type == ModelRoleType.orchestrator:
                    if model_settings.provider == LLMProviderType.openrouter:
                        model = model.with_structured_output(
                            RoutingDecision,
                            include_raw=True,
                            method="json_schema",
                            strict=True,
                            provider={"require_parameters": True},
                        )
                    elif model_settings.provider == LLMProviderType.groq:
                        model = model.with_structured_output(
                            RoutingDecision,
                            include_raw=True,
                            method="json_schema",
                            strict=True,
                        )
                    else:
                        model = model.with_structured_output(
                            RoutingDecision, include_raw=True
                        )
                elif role_type == ModelRoleType.retriever:
                    tool_choice = (
                        {"tool_choice": "auto"}
                        if model_settings.provider == LLMProviderType.groq
                        else {}
                    )
                    model = model.bind_tools(
                        [base_kb_search_tool, visualizer_kb_search_tool], **tool_choice
                    )

            setattr(self, role_type.name, model)

    def _build_kb_search_tool(self):
        mode = self.knowledge_graph_indexer.kg_search_settings.analyst_retrieval_mode
        if mode == "optimized":
            reranker_settings = getattr(
                getattr(self, "models_settings", None), "reranker", None
            )
            if (
                self.knowledge_graph_indexer.kg_search_settings.analyst_reranker_mode
                == "ollama_llm_rerank"
                and getattr(
                    getattr(self, "chat_limits_settings", None),
                    "shared_quotas_enabled",
                    False,
                )
            ):
                raise ValueError(
                    "ollama_llm_rerank is not supported while shared chat quotas are enabled"
                )
            analyst_retrieval_pipeline = AnalystRetrievalPipeline(
                self.knowledge_graph_indexer,
                reranker_settings=reranker_settings,
            )
            return search_knowledge_base(analyst_pipeline=analyst_retrieval_pipeline)
        if mode == "legacy_vector_context":
            legacy_retriever = self.knowledge_graph_indexer.get_retriever(
                self.knowledge_graph_indexer.kg_search_settings.retriever_params
            )
            return search_knowledge_base(retriever=legacy_retriever)
        raise ValueError(f"Unsupported analyst retrieval mode: {mode}")

    def _build_visualizer_tool(self):
        mode = self.knowledge_graph_indexer.kg_search_settings.visualizer_retrieval_mode
        if mode == "optimized":
            visualizer_retrieval_pipeline = VisualizerRetrievalPipeline(
                self.knowledge_graph_indexer
            )
            return get_subgraphs_to_visualize(
                visualizer_pipeline=visualizer_retrieval_pipeline, structured=True
            )
        if mode == "legacy_vector_context":
            legacy_retriever = self.knowledge_graph_indexer.get_retriever(
                self.knowledge_graph_indexer.kg_search_settings.visualizer_retriever_params
            )
            return get_subgraphs_to_visualize(
                retriever=legacy_retriever,
                structured=True,
                graph_access=RetrievalStoreAccess(self.knowledge_graph_indexer),
            )
        raise ValueError(f"Unsupported visualizer retrieval mode: {mode}")

    def _init_nodes(self):
        """Initializes workflow graph nodes and edges.

        Creates the LangGraph workflow structure:
        - Adds all agent nodes (mentor, analyst, orchestrator, researcher, retriever, visualizer)
        - Defines edges: START -> orchestrator -> conditional routing -> agents -> orchestrator
        - Orchestrator acts as central router, directing flow based on conversation state
        """
        # Add all agent nodes to the workflow graph
        self.workflow.add_node("mentor", self.mentor_node)
        self.workflow.add_node("analyst", self.analyst_node)
        self.workflow.add_node("orchestrator", self.orchestrator_node)
        self.workflow.add_node("researcher", self.researcher_node)
        self.workflow.add_node("retriever", self.retriever_node)
        self.workflow.add_node("visualizer", self.visualizer_node)

        self.workflow.add_edge(START, "orchestrator")

        self.workflow.add_conditional_edges(
            "orchestrator",
            self.get_next_step,
            {
                ModelRoleType.analyst.name: "analyst",
                ModelRoleType.mentor.name: "mentor",
                ModelRoleType.researcher.name: "researcher",
                ModelRoleType.retriever.name: "retriever",
                "visualizer": "visualizer",
                "__end__": END,
            },
        )

        self.workflow.add_edge("retriever", "orchestrator")
        self.workflow.add_edge("researcher", "orchestrator")
        self.workflow.add_edge("visualizer", "orchestrator")
        self.workflow.add_edge("mentor", "orchestrator")
        self.workflow.add_edge("analyst", "orchestrator")

    def get_checkpointer(self):
        """Builds a MongoDBSaver checkpointer."""
        try:
            mongo_cfg = self.storage_settings.checkpoint_storage
            client = MongoClient(mongo_cfg.uri.get_secret_value())
            saver = MongoDBSaver(client, db_name=mongo_cfg.db_name)
            logger.info("LangGraph MongoDB checkpointer initialized")
            return saver
        except Exception:
            logger.warning(
                "MongoDB checkpointer unavailable, falling back to MemorySaver"
            )
        return MemorySaver()

    @staticmethod
    def get_next_step(state: State) -> str:
        """Extracts the next routing step from workflow state.

        Args:
            state: Current workflow state containing next_step decision.

        Returns:
            Name of the next agent node to execute.
        """
        return state.next_step

    @staticmethod
    def format_conversation_history(
        messages: list, max_message_chars: int = 1200
    ) -> str:
        """Formats conversation messages into a readable history string.

        Args:
            messages: List of conversation messages.
            max_message_chars: Maximum content length per message before deterministic compression.

        Returns:
            Formatted conversation history with agent labels and content.
        """
        text = ""
        for message in messages:
            text += f"<message role={message.additional_kwargs.get('agent', message.type)}>\n"
            text += "<content>\n"
            text += f"{compress_text(str(message.content), max_message_chars)}\n"
            text += "</content>\n"
            text += "</message>"

        return text

    @staticmethod
    def _with_session_summary(conversation_history: str, session_summary: str) -> str:
        if not session_summary:
            return conversation_history
        return (
            "<older_conversation_summary>\n"
            f"{session_summary}\n"
            "</older_conversation_summary>\n\n"
            f"{conversation_history}"
        )

    def create_messages_to_pass(
        self,
        role_type: ModelRoleType,
        state: State,
        prompt_template_arguments: tuple,
        conversation_history_limit: int = DEFAULT_RECENT_MESSAGE_LIMIT,
    ) -> list[tuple[str, str]]:
        """Creates formatted message list for agent invocation.

        Builds prompt messages by:
        1. Extracting required data from state based on template arguments
        2. Formatting prompt template with extracted data
        3. Returning system instruction + formatted user prompt

        Args:
            role_type: Type of agent receiving the messages.
            state: Current workflow state.
            prompt_template_arguments: Tuple of required template argument names.
            conversation_history_limit: The maximum number of last messages passed to the agent.

        Returns:
            List of (role, content) tuples for model invocation.
        """
        prompt_kwargs = {}

        # Extract user's latest input if needed
        if "input_text" in prompt_template_arguments:
            user_messages = [
                message for message in state.messages if message.type == "human"
            ]
            prompt_kwargs["input_text"] = user_messages[-1].content

        # Add context (KB results, research findings, etc.)
        if "context" in prompt_template_arguments:
            prompt_kwargs["context"] = state.context
            # Notify if visualization was generated
            if (
                "visual_artifact" in prompt_template_arguments
                and state.visual_artifacts
            ):
                prompt_kwargs["context"] += "\nVisual artifact generated"

        if "conversation_history" in prompt_template_arguments:
            conversation_history = self.format_conversation_history(
                state.messages[-conversation_history_limit:]
            )
            prompt_kwargs["conversation_history"] = self._with_session_summary(
                conversation_history,
                state.session_summary,
            )

        prompt, system_prompt = self.prompts[role_type]
        prompt = prompt.format(**prompt_kwargs)

        return [("system", system_prompt["system_instruction"]), ("human", prompt)]

    async def call_model(
        self, messages_to_pass: list, role_type: ModelRoleType, **kwargs
    ) -> AIMessage | None:
        """Invokes one chat agent with bounded, status-aware retry behavior."""
        if role_type == ModelRoleType.researcher:
            model_type = kwargs.get("model_type")
            model = getattr(self, role_type.name + model_type)
            run_name = f"{role_type.name}{model_type}"
            provider_settings = getattr(
                self.models_settings.researcher, model_type.lstrip("_")
            )
        else:
            model = getattr(self, role_type.name)
            run_name = role_type.name
            provider_settings = getattr(self.models_settings, role_type.name)

        if transfer_policy_active():
            messages_to_pass = [
                (role, redact(content)) for role, content in messages_to_pass
            ]

        context = get_current_chat_turn()
        provider = getattr(provider_settings, "provider", "ollama")
        observation = ProviderAttempt(context, "model", provider, role_type.name)
        try:
            self.chat_limit_service.begin_llm_call(context, role_type.name)
        except Exception:
            observation.rejected()
            raise
        attempt_number = 0
        while True:
            attempt_number += 1
            try:
                binding = await self.chat_limit_service.reserve_llm_attempt(
                    context,
                    provider,
                    role_type.name,
                    model_settings=provider_settings,
                    messages=messages_to_pass,
                )
            except Exception:
                observation.rejected()
                raise
            try:
                with observation.dispatch(attempt_number), binding or nullcontext():
                    response = await model.ainvoke(
                        messages_to_pass, config={"run_name": run_name}
                    )
                    if (
                        binding
                        and provider == LLMProviderType.openrouter
                        and isinstance(response, AIMessage)
                        and response.response_metadata.get("finish_reason") == "error"
                    ):
                        # A choice-bearing SSE error can arrive as a normal SDK return.
                        raise AIServiceUnavailable()
                usage_response = (
                    response.get("raw")
                    if role_type == ModelRoleType.orchestrator
                    and isinstance(response, dict)
                    else response
                )
                observation.observe_model_response(usage_response)
                self.chat_limit_service.record_model_usage(context, usage_response)
                if role_type == ModelRoleType.orchestrator:
                    return self._normalize_routing_decision(
                        response,
                        allow_parsed_text=provider
                        in (
                            LLMProviderType.ollama,
                            LLMProviderType.openrouter,
                            LLMProviderType.groq,
                        ),
                        require_native_json=provider == LLMProviderType.groq,
                    )
                return response
            except (
                UserFacingChatError,
                EvaluationBudgetUnavailable,
                EvaluationBudgetExceeded,
            ):
                raise
            except Exception as exc:
                should_retry = (
                    attempt_number == 1
                    and is_transient_provider_error(exc)
                    and self.chat_limit_service.claim_retry(context)
                )
                if should_retry:
                    logger.warning(
                        "Retrying transient chat-model failure",
                        role=role_type.name,
                        error_type=self._classify_error(exc),
                    )
                    await asyncio.sleep(1.0 + random.uniform(0.0, 0.25))
                    continue

                err_type = self._classify_error(exc)
                logger.error(
                    "Chat-model invocation failed",
                    role=role_type.name,
                    error_type=err_type,
                )
                raise self._user_facing_model_error(exc, err_type) from exc

    @staticmethod
    def _classify_error(exc: BaseException) -> str:
        """Bucket an exception into a coarse `error_type` tag for observability."""
        name = type(exc).__name__
        msg = str(exc)
        if isinstance(exc, UnicodeEncodeError) or "surrogates not allowed" in msg:
            return "unicode_encode_error"
        if (
            name in ("OutputParserException", "ValidationError")
            or "validation error" in msg.lower()
        ):
            return "structured_output_parse_error"
        if (
            name in ("TimeoutError", "ReadTimeout", "WriteTimeout", "ConnectTimeout")
            or "timeout" in msg.lower()
        ):
            return "timeout"
        if "connection" in msg.lower() or name in ("ConnectError", "ConnectionError"):
            return "connection_error"
        return "unexpected"

    @staticmethod
    def _user_facing_model_error(
        exc: BaseException, error_type: str
    ) -> UserFacingChatError:
        """Maps provider failures to stable public error categories."""
        status = provider_status_code(exc)
        if status == 429:
            return AIServiceCapacity()
        if status in {401, 403, 404}:
            return AIServiceConfiguration()
        if status in {400, 422}:
            return AIRequestRejected()
        if error_type == "structured_output_parse_error":
            return AIResponseInvalid()
        if error_type == "unicode_encode_error":
            return AIRequestRejected()
        return AIServiceUnavailable()

    async def call_tools(self, response: Any) -> dict[str, Any]:
        """Executes at most the first recognized tool call."""
        tool_calls = list(getattr(response, "tool_calls", []) or [])
        recognized = [call for call in tool_calls if call.get("name") in self.tools]
        if len(tool_calls) > 1:
            logger.warning(
                "Discarding excess model tool calls",
                returned_count=len(tool_calls),
                executed_count=min(1, len(recognized)),
            )
        if not recognized:
            return {}

        tool_call = recognized[0]
        tool_name = tool_call["name"]
        safe_tool_name = tool_name if tool_name in TOOLS else "other"
        try:
            logger.info("Executing tool", tool_name=safe_tool_name)
            selected_tool = self.tools[tool_name]
            tool_input = tool_call.get("args", {})
            if (
                getattr(selected_tool, "response_format", None)
                == "content_and_artifact"
            ):
                tool_input = {
                    "type": "tool_call",
                    "name": tool_name,
                    "id": tool_call.get("id") or tool_name,
                    "args": tool_input,
                }
            with retrieval_tool(tool_name) as review_config:
                if review_config is None:
                    result = await selected_tool.ainvoke(tool_input)
                else:
                    result = await selected_tool.ainvoke(
                        tool_input, config=review_config
                    )
        except UserFacingChatError:
            raise
        except Exception as exc:
            logger.error(
                "Workflow tool failed",
                tool_name=safe_tool_name,
                error_type=self._classify_error(exc),
            )
            return {}
        return {tool_name: result} if result is not None else {}

    @staticmethod
    def _deterministic_route(state: State) -> str | None:
        """Deterministic routing decisions.

        Returns the next step name if the context + last message uniquely determine it, otherwise None.
        """
        ctx = state.context or ""

        # Priority 0: terminal signals set earlier in this turn.
        if (
            state.request_scope == "out_of_scope"
            or state.sources_exhausted
            or state.retrieval_limitation
        ):
            return "__end__"
        # Retriever serializes its one tool result as the top-level object.
        if (
            ctx.startswith('{"get_subgraphs_to_visualize":')
            and not state.retriever_empty
        ):
            return "visualizer"
        if "[RESEARCH_COMPLETE]" in ctx:
            return ModelRoleType.analyst.name
        if state.retriever_empty:
            return ModelRoleType.researcher.name
        if (
            "Visual artifact generated" in ctx
            or "Visualization failed" in ctx
            or VISUALIZATION_EMPTY_CONTEXT in ctx
        ):
            return "__end__"

        # Priority 1: if an agent (analyst/mentor) has already produced a response this turn,
        # its message is the last one in state.messages. Workers add additional_kwargs["agent"]
        # to their response; presence of that tag means the turn is complete.
        if state.messages:
            last = state.messages[-1]
            agent_tag = (
                last.additional_kwargs.get("agent", "")
                if hasattr(last, "additional_kwargs")
                else ""
            )
            if agent_tag in ("[ANALYST]", "[MENTOR]"):
                return "__end__"

        # Priority 2: KB results are in context, route to analyst for synthesis.
        if "search_knowledge_base" in ctx:
            return ModelRoleType.analyst.name

        # Priority 3: web research findings are in context (covered by RESEARCH_COMPLETE above,
        # but handle the case where the sentinel got stripped).
        if "## Web Research Findings" in ctx:
            return ModelRoleType.analyst.name

        # Context is empty or unrecognized; an LLM classifier is needed for intent routing.
        return None

    async def orchestrator_node(self, state: State) -> dict[str, Any]:
        """Orchestrator agent: central router that decides next workflow step.

        Fast path: when the context uniquely determines the next step (sentinels, KB results,
        agent completion), route deterministically without any LLM call. This eliminates ~80%
        of orchestrator LLM traffic based on log analysis.

        Slow path: when intent is ambiguous (empty context, fresh human question), call the
        Orchestrator LLM with the structured-output schema for intent classification.

        Args:
            state: Current workflow state.

        Returns:
            Dictionary with next_step routing decision.
        """
        ctx = state.context or ""

        deterministic = self._deterministic_route(state)
        if deterministic is not None:
            logger.info("[ORCHESTRATOR] Deterministic route", next_step=deterministic)
            return self._route_with_constraints(
                state, deterministic, state.request_scope
            )

        messages_to_pass = self.create_messages_to_pass(
            ModelRoleType.orchestrator,
            state,
            ("conversation_history", "context", "visual_artifact"),
        )
        response = await self.call_model(messages_to_pass, ModelRoleType.orchestrator)

        if not response:
            raise AIResponseInvalid()

        request_scope = response.request_scope
        next_step = "__end__" if request_scope == "out_of_scope" else response.next_step
        needs_graph_lookup = (
            next_step == "visualizer" and "get_subgraphs_to_visualize" not in ctx
        )
        if request_scope == "ambiguous" and (
            next_step in ("retriever", "researcher") or needs_graph_lookup
        ):
            route = {
                **self._retrieval_limitation("clarification_required"),
                "next_step": "__end__",
            }
        else:
            if needs_graph_lookup:
                logger.warning(
                    "[ORCHESTRATOR] No graph data for visualizer. Routing to retriever."
                )
                next_step = ModelRoleType.retriever.name
                turn = get_current_chat_turn()
                if turn and turn.observe_serving:
                    metrics.add("chat_fallbacks", cause="missing_graph_data")

            route = self._route_with_constraints(state, next_step, request_scope)
        logger.info(
            "[ORCHESTRATOR] Routing decision",
            next_step=route["next_step"],
            request_scope=request_scope,
        )
        return {**route, "request_scope": request_scope, "routing_validated": True}

    @staticmethod
    def _route_with_constraints(
        state: State, next_step: str, request_scope: str
    ) -> dict[str, Any]:
        """Apply the current turn's constraints to every proposed Researcher route."""
        if next_step != "researcher":
            return {"next_step": next_step}

        graph_requested, local_only = explicit_turn_instructions(state.messages)
        if graph_requested or local_only:
            if request_scope == "in_scope" and state.retrieval_status == "not_run":
                return {"next_step": "retriever"}
            reason = (
                "graph_unavailable"
                if graph_requested
                else ("local_only_miss" if state.retriever_empty else "lookup_failed")
            )
            return {
                **LearnerWorkflow._retrieval_limitation(reason),
                "next_step": "__end__",
            }

        turn = get_current_chat_turn()
        if turn and turn.observe_serving and state.retriever_empty:
            metrics.add("chat_fallbacks", cause=state.retrieval_status)
        return {"next_step": next_step}

    @staticmethod
    def _retrieval_limitation(reason: RetrievalLimitation) -> dict[str, Any]:
        logger.info("Local retrieval limited", reason=reason)
        return {
            "retrieval_limitation": reason,
            "context": "",
            "context_evidence": None,
            "visual_artifacts": [],
            "retriever_empty": False,
        }

    @staticmethod
    def _normalize_routing_decision(
        response: Any,
        *,
        allow_parsed_text: bool = False,
        require_native_json: bool = False,
    ) -> RoutingDecision:
        """Validate the raw structured envelope before making routing decisions."""
        if not isinstance(response, dict) or set(response) != {
            "raw",
            "parsed",
            "parsing_error",
        }:
            raise AIResponseInvalid()
        raw = response["raw"]
        if not isinstance(raw, AIMessage) or raw.invalid_tool_calls:
            raise AIResponseInvalid()
        calls = raw.tool_calls
        if require_native_json and (
            calls
            or raw.additional_kwargs.get("refusal")
            or raw.response_metadata.get("finish_reason") != "stop"
            or not isinstance(response["parsed"], RoutingDecision)
        ):
            raise AIResponseInvalid()
        try:
            if calls:
                if (
                    len(calls) != 1
                    or calls[0].get("name") != "RoutingDecision"
                    or raw.content
                    or response["parsing_error"] is not None
                ):
                    raise ValueError("invalid routing tool envelope")
                decision = RoutingDecision.model_validate(
                    calls[0].get("args"), strict=True
                )
                parsed = response["parsed"]
                if not isinstance(parsed, RoutingDecision) or parsed != decision:
                    raise ValueError("conflicting routing decision")
                return decision
            if response["parsing_error"] is not None:
                raise ValueError("conflicting text envelope")
            if not isinstance(raw.content, str):
                raise ValueError("routing text is not a string")

            def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                result: dict[str, Any] = {}
                for key, value in pairs:
                    if key in result:
                        raise ValueError("duplicate routing field")
                    result[key] = value
                return result

            value = json.loads(raw.content, object_pairs_hook=unique_fields)
            decision = RoutingDecision.model_validate(value, strict=True)
            # JSON schema mode can return both raw JSON and a parsed decision.
            parsed = response["parsed"]
            if parsed is not None and (
                not allow_parsed_text
                or not isinstance(parsed, RoutingDecision)
                or parsed != decision
            ):
                raise ValueError("conflicting routing decision")
            return decision
        except (ValueError, TypeError, ValidationError) as exc:
            logger.warning(
                "Routing response failed validation",
                error_type=type(exc).__name__,
                parser_error_type=type(response["parsing_error"]).__name__,
                tool_calls=len(calls),
            )
            raise AIResponseInvalid() from None

    async def retriever_node(self, state: State) -> dict[str, Any]:
        """Validate one local tool selection before executing it."""
        messages_to_pass = self.create_messages_to_pass(
            ModelRoleType.retriever, state, ("input_text", "conversation_history")
        )
        response = await self.call_model(messages_to_pass, ModelRoleType.retriever)
        graph_requested, _ = explicit_turn_instructions(state.messages)
        calls = (
            [*response.tool_calls, *response.invalid_tool_calls]
            if isinstance(response, AIMessage)
            else []
        )
        name = calls[0].get("name") if len(calls) == 1 else None
        graph_selected = name == "get_subgraphs_to_visualize"

        def failed(status: str) -> dict[str, Any]:
            logger.info("Local retrieval failed", retrieval_status=status)
            reason = (
                "graph_unavailable"
                if graph_requested or graph_selected
                else "lookup_failed"
            )
            return {**self._retrieval_limitation(reason), "retrieval_status": status}

        if response is None or (isinstance(response, AIMessage) and not calls):
            return failed("no_tool_call")
        if (
            not isinstance(response, AIMessage)
            or response.invalid_tool_calls
            or name not in ("search_knowledge_base", "get_subgraphs_to_visualize")
            or (graph_requested and not graph_selected)
        ):
            return failed("invalid_model_output")

        try:
            if graph_selected:
                QueryListInput.model_validate(calls[0].get("args"))
            else:
                search = KnowledgeSearchInput.model_validate(calls[0].get("args"))
                if search.topic_policy == "broad" and (
                    state.request_scope != "in_scope" or not state.routing_validated
                ):
                    return failed("invalid_model_output")
        except ValidationError:
            return failed("invalid_model_output")

        tool_results = await self.call_tools(response)
        context_evidence = None
        try:
            kb_result = tool_results.get("search_knowledge_base")
            if isinstance(kb_result, ToolMessage):
                if kb_result.status == "error":
                    return failed("tool_error")
                if kb_result.artifact is not None:
                    context_evidence = ResponseEvidence.model_validate(
                        kb_result.artifact
                    )
                tool_results["search_knowledge_base"] = kb_result.content
            retrieval_status = self._assess_retrieval_results(tool_results)
        except ValueError:
            return failed("tool_error")

        if retrieval_status == "tool_error":
            return failed(retrieval_status)
        logger.info("Local retrieval assessed", retrieval_status=retrieval_status)
        adequate = retrieval_status == "adequate"
        return {
            "context": json.dumps(tool_results, ensure_ascii=False) if adequate else "",
            "context_evidence": context_evidence if adequate else None,
            "retriever_empty": not adequate,
            "retrieval_status": retrieval_status,
        }

    # Minimum score a retrieved item must have for us to treat the retrieval as useful.
    _KB_MIN_USEFUL_SCORE = 0.30

    @classmethod
    def _assess_retrieval_results(cls, tool_results: dict[str, Any] | None) -> str:
        """Classifies retrieval output without conflating distinct failure modes."""
        for tool_name, value in (tool_results or {}).items():
            if tool_name == "get_subgraphs_to_visualize":
                GraphToolResult.model_validate(value)
                return "adequate"
            if tool_name != "search_knowledge_base" or not isinstance(value, str):
                continue

            result = value.strip()
            if result == RETRIEVAL_NO_RESULTS:
                return "no_results"
            if result == RETRIEVAL_BELOW_THRESHOLD:
                return "below_threshold"
            if result == RETRIEVAL_TOPIC_MISMATCH:
                return "topic_mismatch"
            if "[RELATION]" not in result and "[SOURCE]" not in result:
                return "tool_error"

            scores = re.findall(r"\(Score:\s*([\d.]+)", result)
            if scores and not any(
                float(score) >= cls._KB_MIN_USEFUL_SCORE for score in scores
            ):
                return "below_threshold"
            return "adequate"

        return "tool_error"

    async def researcher_node(self, state: State) -> dict[str, Any]:
        """Researcher agent: conducts web research for information not in knowledge base.

        Two-phase process:
            1. researcher_with_tools: analyzes request and calls deep_web_research tool
            2. researcher_structured: synthesizes search results into structured ResearchResult

        Outputs structured findings with:
            - key_findings: synthesized summary of relevant information
            - sources: list of web sources with titles, URLs, and types
            - confidence_level: assessment of source quality (high/medium/low)
            - status: success, partial_match, or no_relevant_info

        Args:
            state: Current workflow state.

        Returns:
            Dictionary with updated context containing formatted research findings.
        """
        model_name = ModelRoleType.researcher.name.upper()
        messages_to_pass = self.create_messages_to_pass(
            ModelRoleType.researcher,
            state,
            ("input_text", "context", "conversation_history"),
        )

        response = await self.call_model(
            messages_to_pass, ModelRoleType.researcher, model_type="_with_tools"
        )
        logger.debug(f"[{model_name}] Initial response received")

        # Execute tools and synthesize results
        if response and response.tool_calls:
            tool_call_results = await self.call_tools(response)

            if tool_call_results:
                # Format tool results for structured output model
                tool_results_text = "\n\n".join(
                    [
                        f"Tool: {tool_name}\n{result.content if isinstance(result, ToolMessage) else result}"
                        for tool_name, result in tool_call_results.items()
                    ]
                )

                # Create clean message history for researcher_structured
                clean_messages = [
                    *messages_to_pass,
                    ("assistant", response.text),
                    (
                        "human",
                        f"Here are the search results:\n\n{tool_results_text}\n\n.",
                    ),
                ]

                # Get structured research output
                research_result = await self.call_model(
                    clean_messages, ModelRoleType.researcher, model_type="_structured"
                )

                if research_result:
                    logger.info(
                        f"[{model_name}] Research status: {research_result.status}, "
                        f"confidence: {research_result.confidence_level}"
                    )

                    if (
                        research_result.status == "no_relevant_info"
                        or not research_result.key_findings.strip()
                    ):
                        logger.warning(
                            f"[{model_name}] Web evidence did not establish the requested topic; marking sources_exhausted."
                        )
                        return {
                            "context": "",
                            "context_evidence": None,
                            "retriever_empty": False,
                            "sources_exhausted": True,
                        }

                    # Format research findings with sources for analyst. Strip any prior
                    # `retriever_empty`-era context so we don't concatenate stale markers.
                    base_ctx = (
                        state.context
                        if "[RESEARCH_COMPLETE]" not in (state.context or "")
                        else ""
                    )
                    formatted_context = f"{base_ctx}\n\n## Web Research Findings\n\n{redact(research_result.key_findings)}".lstrip()
                    evidence = (
                        state.context_evidence.model_copy(deep=True)
                        if base_ctx and state.context_evidence
                        else ResponseEvidence()
                    )
                    if research_result.sources:
                        formatted_context += "\n\n### Sources:\n"
                        for source in research_result.sources:
                            display_title = redact(source.get("title", "Unknown"))
                            display_url = redact(source.get("url", ""))
                            formatted_context += (
                                f"- [{display_title}]({display_url}) "
                                f"({redact(source.get('type', 'web'))})\n"
                            )
                            url = validated_web_url(display_url)
                            title = redact((source.get("title") or "").strip())
                            if url or title:
                                row = ResponseSource(
                                    kind="web",
                                    source_id=f"web:{url}" if url else None,
                                    url=url,
                                    title=title or None,
                                )
                                if not any(
                                    existing == row
                                    or (url and existing.source_id == row.source_id)
                                    for existing in evidence.sources
                                ):
                                    evidence.sources.append(row)

                    return {
                        "context": formatted_context + "\n[RESEARCH_COMPLETE]",
                        "context_evidence": evidence,
                        "retriever_empty": False,
                        "sources_exhausted": False,
                    }

        if state.retriever_empty:
            logger.warning(
                f"[{model_name}] No search result generated and retriever was empty. Marking sources_exhausted."
            )
            return {"context": "", "context_evidence": None, "sources_exhausted": True}
        logger.warning(
            f"[{model_name}] No search result generated, returning original context"
        )
        return {"context": state.context}

    async def analyst_node(self, state: State) -> dict[str, Any]:
        """Analyst agent: synthesizes retrieved data into professional technical responses.

        Acts as the "Internal Scribe" that combines:
            - Knowledge base facts (from Retriever)
            - Web research findings (from Researcher)

        Into a cohesive, well-formatted response with:
            - Technical precision (LaTeX for formulas, proper ML nomenclature)
            - Structural clarity (Markdown headers, tables, bolding)
            - Source attribution (KB vs. web sources)

        Args:
            state: Current workflow state.

        Returns:
            Dictionary with analyst's response message.
        """
        model_name = ModelRoleType.analyst.name.upper()
        messages_to_pass = self.create_messages_to_pass(
            ModelRoleType.analyst, state, ("input_text", "context")
        )
        response = await self.call_model(messages_to_pass, ModelRoleType.analyst)

        if response:
            content, stripped = response.content, ""
            if isinstance(content, str):
                stripped = content.strip()
                if stripped.startswith("```"):
                    stripped = (
                        stripped[stripped.index("\n") + 1 :]
                        if "\n" in stripped
                        else stripped[3:]
                    )
                if stripped.endswith("```"):
                    stripped = stripped[: stripped.rfind("```")]
                stripped = stripped.strip()
                if stripped:
                    response.content = stripped
                    response.additional_kwargs["agent"] = f"[{model_name}]"
                    if state.context_evidence:
                        response.additional_kwargs["response_evidence"] = (
                            state.context_evidence.model_dump(mode="json")
                        )
                    return {
                        "messages": [response],
                        "context": "",
                        "context_evidence": None,
                    }

        logger.warning(
            f"[{model_name}] No meaningful response generated, returning empty messages for fallback handling"
        )
        return {"messages": []}

    async def mentor_node(self, state: State) -> dict[str, list]:
        """Mentor agent: conducts Socratic interview practice and technical questioning.

        Acts as a Senior Technical Interviewer that:
            - Uses retrieved context as "Ground Truth" to fact-check user answers
            - Applies Socratic method: asks follow-up questions to expose logic gaps
            - Provides targeted explanations when user is fundamentally stuck

        Args:
            state: Current workflow state.

        Returns:
            Dictionary with mentor's response message.
        """
        model_name = ModelRoleType.mentor.name.upper()
        messages_to_pass = self.create_messages_to_pass(
            ModelRoleType.mentor, state, ("conversation_history", "context")
        )
        response = await self.call_model(messages_to_pass, ModelRoleType.mentor)
        if response:
            response.additional_kwargs["agent"] = f"[{model_name}]"
            if state.context_evidence:
                response.additional_kwargs["response_evidence"] = (
                    state.context_evidence.model_dump(mode="json")
                )
            return {"messages": [response]}

        logger.warning(
            f"[{model_name}] No response generated, returning empty messages for fallback handling"
        )
        return {"messages": []}

    async def visualizer_node(self, state: State) -> dict[str, Any]:
        """Append the validated graph and its full retrieval queries."""
        try:
            raw = json.loads(state.context)["get_subgraphs_to_visualize"]
            result = GraphToolResult.model_validate(raw)
        except (ValueError, KeyError, TypeError):
            logger.warning("[VISUALIZER] Invalid structured graph tool result")
            return self._retrieval_limitation("graph_unavailable")
        if result.graph is None:
            return self._retrieval_limitation("graph_unavailable")
        graph = result.graph.model_copy(update={"retrieval_queries": result.queries})
        return {
            "visual_artifacts": [
                *state.visual_artifacts,
                graph.model_dump(mode="json"),
            ],
            "context": "Visual artifact generated",
            "context_evidence": None,
        }

    def run(self) -> Any:
        """Compiles and returns the executable workflow graph.

        Returns:
            Compiled LangGraph workflow ready for invocation.
        """
        return self.workflow.compile(checkpointer=self.get_checkpointer())

    def show_graph(self, jupyter_notebook: bool = False) -> None:
        """Visualizes the workflow graph structure.

        Args:
            jupyter_notebook: If True, returns IPython display object for notebooks. If False, opens graph image in
                              system viewer.

        Returns:
            IPython display object if jupyter_notebook=True, None otherwise.
        """
        graph = self.run()
        png_graph = graph.get_graph().draw_mermaid_png()
        if jupyter_notebook:
            try:
                from IPython.display import Image as IPyImage
                from IPython.display import display
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError(
                    "IPython is required for jupyter_notebook=True."
                ) from e

            return display(IPyImage(png_graph))

        try:
            from PIL import Image as PILImage
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("Pillow is required for show_graph().") from e

        img = PILImage.open(BytesIO(png_graph))
        img.show()


if __name__ == "__main__":
    # ...
    """
    from backend.configs.storage import StorageSettings
    from langgraph.errors import GraphRecursionError

    tavily_settings = TavilySettings()
    models_settings = ModelSettings()
    path_settings = PathSettings()
    kg_search_settings = KnowledgeGraphSearchSettings()

    # For local storage configuration. Comment the lines below to use non-local
    storage_settings = StorageSettings()
    # storage_settings.document_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)
    # storage_settings.index_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)
    # storage_settings.vector_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)
    # storage_settings.property_graph_storage = LocalStorageSettings(storage_path=path_settings.local_storage_dir)

    workflow = LearnerWorkflow(models_settings, path_settings, storage_settings, tavily_settings, kg_search_settings)
    graph = workflow.run()
    # workflow.show_graph()
    # messages = ('Visualize my knowledge about neural networks',)
    messages = ("Research the latest developments in LLM fine-tuning",)
    # messages = ("What information do I have about attention mechanism?",)
    # "What information do I have about EAGLE?",
    # "What information do I have about attention mechanism?",
    # "Tell me please more about VAE",
    # "Can you please visualize this information?")

    try:
        for message in messages:
            state = asyncio.run(
                graph.ainvoke({"messages": [message]}, config={"recursion_limit": 25, "configurable": {"thread_id": 1}})
            )
    except GraphRecursionError as e:
        logger.error(f"Workflow exceeded recursion limit: {e}")

    print(state["visual_artifacts"][-1])
    """
