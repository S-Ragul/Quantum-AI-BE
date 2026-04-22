import json
import asyncio
from typing import AsyncGenerator

from src.domain.interfaces.services.i_compiled_graph import ICompiledGraph
from src.domain.interfaces.services.i_llm_service import ILLMService
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer
from config.settings import settings

_GREETING_TRIGGER = "__init__"


class ChatUseCase:
    def __init__(self, graph: ICompiledGraph, llm_service: ILLMService):
        self._graph = graph
        self._llm_service = llm_service

    # ── Streaming execute ──────────────────────────────────────────────────

    async def stream(self, session_id: str, message: str) -> AsyncGenerator[str, None]:
        from src.domain.value_objects.conversation_stage import ConversationStage

        def _sse(data: dict) -> str:
            return f"data: {json.dumps(data)}\n\n"

        is_greeting = message.strip() == _GREETING_TRIGGER
        trigger_type = "greeting_init" if is_greeting else "user_message"

        # Open ONE trace for the entire request so every graph node, LLM call,
        # embedding, and reranker call attaches as a child observation.
        with tracer.trace(name="chat_request", session_id=session_id):
            # Log the incoming request as the first span
            tracer.span(
                tracer.get_current_trace(),
                name="request_meta",
                input_data={
                    "message": message[:500],
                    "trigger_type": trigger_type,
                    "session_id": session_id,
                },
            )

            # Rewrite query using prior conversation history (async).
            # Skip for the greeting init trigger and for CTA stages (user typing name/email).
            search_query = "" if is_greeting else await self._aget_search_query(session_id, message)

            input_data = self._build_input(message, session_id, search_query, trigger_type)
            config = {"configurable": {"thread_id": session_id}}

            # Node name → human-readable status label
            _STATUS = {
                "input_guard": "Analyzing your message...",
                "retrieval": "Searching knowledge base...",
                "reranking": "Ranking results...",
                "sales": "Generating response...",
                "cta_llm": "Processing your request...",
                "cta_tool": "Saving your information...",
                "output_guard": "Finalizing response...",
                "url_ingest": "Ingesting URL content...",
            }

            tokens_emitted = False
            final_response = ""
            is_safe = True
            conversation_stage = ConversationStage.GREETING.value
            sources: list[str] = []

            try:
                async with asyncio.timeout(90):  # 90 s hard cap — prevents hanging requests
                    async for event in self._graph.astream_events(input_data, config, version="v2"):
                        etype = event["event"]
                        name = event.get("name", "")
                        data = event.get("data", {})

                        # Node started → emit status indicator
                        if etype == "on_chain_start" and name in _STATUS:
                            yield _sse({"type": "status", "message": _STATUS[name]})

                        # LLM token stream (from cta_llm or any ChatModel node)
                        elif etype == "on_chat_model_stream":
                            chunk = data.get("chunk")
                            content = getattr(chunk, "content", "") if chunk else ""
                            if content:
                                tokens_emitted = True
                                yield _sse({"type": "token", "content": content})

                        # Capture response + stage + sources from node completion events
                        elif etype == "on_chain_end" and name in _STATUS:
                            output = data.get("output")
                            if isinstance(output, dict):
                                if output.get("response"):
                                    final_response = output["response"]
                                if "is_safe" in output:
                                    is_safe = output["is_safe"]
                                if output.get("sources"):
                                    sources = output["sources"]
                                stage = output.get("conversation_stage")
                                if stage is not None:
                                    conversation_stage = (
                                        stage.value if hasattr(stage, "value") else str(stage)
                                    )

                # Read final state — most reliable source of truth
                try:
                    final_state = await self._graph.aget_state(config)
                    if final_state and final_state.values:
                        v = final_state.values
                        if v.get("response"):
                            final_response = v["response"]
                        if "is_safe" in v:
                            is_safe = v["is_safe"]
                        stage = v.get("conversation_stage")
                        if stage is not None:
                            conversation_stage = (
                                stage.value if hasattr(stage, "value") else str(stage)
                            )
                except Exception as gs_err:
                    logger.warning(f"ChatUseCase.stream get_state failed: {gs_err!r}")

                # Emit full response if no tokens were streamed (sales_node path)
                if not tokens_emitted and final_response:
                    yield _sse({"type": "response", "content": final_response})

                # Emit sources if any were attributed
                if sources:
                    yield _sse({"type": "sources", "sources": sources})

                yield _sse({
                    "type": "done",
                    "conversation_stage": conversation_stage,
                    "is_safe": is_safe,
                })

            except asyncio.TimeoutError:
                logger.error(f"ChatUseCase.stream | 90 s timeout exceeded | session={session_id}")
                yield _sse({"type": "error", "message": "Request timed out. Please try again."})
                yield _sse({
                    "type": "done",
                    "conversation_stage": conversation_stage,
                    "is_safe": is_safe,
                })
            except Exception as e:
                logger.exception(f"ChatUseCase.stream | session={session_id} | error: {e!r}")
                yield _sse({"type": "error", "message": "Something went wrong. Please try again."})
                yield _sse({
                    "type": "done",
                    "conversation_stage": ConversationStage.GREETING.value,
                    "is_safe": True,
                })

    # ── Shared helpers ─────────────────────────────────────────────────────

    def _build_input(self, message: str, session_id: str, search_query: str, trigger_type: str) -> dict:
        return {
            "user_input": message,
            "trigger_type": trigger_type,
            "session_id": session_id,
            "search_query": search_query,
            "retrieved_chunks": [],
            "is_safe": True,
            "guardrail_reason": "",
            "guardrail_category": "",
            "response": "",
            "validation_errors": [],
            "is_url_ingestion": False,
            "ingested_url": "",
            "buyer_stage": "TOFU",   # set by buyer_stage_classifier_node each turn
            "cta_tool_calls": 0,     # reset each turn; incremented by cta_tool_node
        }

    async def _aget_search_query(self, session_id: str, message: str) -> str:
        """Fetch Redis snapshot and optionally rewrite the query. Async.

        Skips rewriting when:
        - QUERY_REWRITE_ENABLED is False
        - No prior conversation history exists
        - Current stage is a CTA active stage (user is typing name/email, not asking questions)
        """
        if not settings.QUERY_REWRITE_ENABLED:
            return message
        try:
            from src.domain.value_objects.conversation_stage import CTA_ACTIVE_STAGES, ConversationStage
            thread_config = {"configurable": {"thread_id": session_id}}
            snapshot = await self._graph.aget_state(config=thread_config)
            prior_history: list = []
            if snapshot and snapshot.values:
                # Skip rewriting during CTA data-collection stages
                stage_str = snapshot.values.get("conversation_stage", "")
                try:
                    if ConversationStage(stage_str) in CTA_ACTIVE_STAGES:
                        return message
                except ValueError:
                    pass
                prior_history = snapshot.values.get("conversation_history", [])
            if prior_history:
                return await asyncio.to_thread(
                    self._rewrite_query, message, prior_history[-4:]
                )
        except Exception as exc:
            logger.warning(f"ChatUseCase._aget_search_query | error: {exc!r}")
        return message

    def _rewrite_query(self, message: str, history: list[dict]) -> str:
        try:
            system_prompt = (
                "You are a search query rewriter. Given a conversation history and a follow-up "
                "question, rewrite the question into a standalone search query that captures the "
                "full intent without relying on context. Output ONLY the rewritten query, nothing else."
            )
            history_text = "\n".join(
                f"{msg['role'].capitalize()}: {msg['content']}" for msg in history
            )
            user_prompt = f"Conversation history:\n{history_text}\n\nFollow-up question: {message}"
            return self._llm_service.complete(
                system_prompt, user_prompt, metadata={"session_id": "query_rewrite", "node": "query_rewrite"}
            ).strip()
        except Exception as exc:
            logger.warning(f"ChatUseCase._rewrite_query | failed: {exc!r}")
            return message
