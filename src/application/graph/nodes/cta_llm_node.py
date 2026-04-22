from __future__ import annotations

"""
cta_llm_node.py — Explicit LLM node for CTA data collection.

Replaces create_react_agent (opaque sub-graph) with a transparent 2-node loop:
  cta_llm_node  →  [tool_calls?]  →  cta_tool_node (ToolNode)  →  cta_llm_node
  cta_llm_node  →  [no tool_calls]  →  output_guard_node

Message thread design:
  cta_messages stores the FULL conversation thread as interleaved Human+AI messages.
  On each new user turn, the current user_input is appended as HumanMessage before
  invoking the LLM, giving the model complete context of the entire CTA exchange.

Tool result design:
  Tools return structured strings (MEETING_BOOKED, LEAD_SAVED, SUBSCRIPTION_SAVED)
  with a 'topic' field. The LLM composes the final confirmation naturally, deriving
  the product/company name from the topic — no hardcoded strings.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from src.application.graph.state import AgentState
from src.application.services.conversation_service import ConversationService
from src.domain.value_objects.conversation_stage import ConversationStage
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer
from config.settings import settings


_TOOL_RESULT_GUIDANCE = (
    "\n\nWhen a tool returns a result like MEETING_BOOKED, LEAD_SAVED, or SUBSCRIPTION_SAVED:\n"
    "- Write a warm, natural confirmation message.\n"
    "- The 'topic' field indicates the solution area discussed. Use it only as a reference to the topic — "
    "do NOT invent, guess, or derive any company name or brand name from it. Simply say 'our team' when referring to who will follow up.\n"
    "- Then pivot like a seasoned sales rep: briefly mention that we also cover other solution areas "
    "and invite them to explore further if they're interested. "
    "Keep this pivot to 1–2 sentences — natural, not pushy."
)

_CTA_SYSTEM_PROMPTS: dict[str, str] = {
    "conversation": (
        "You are a warm, conversational sales assistant. The user wants to connect with a sales representative.\n\n"
        "Collect their full name and a contact (email or phone number), one piece at a time.\n"
        "Ask naturally — like 'May I have your name?' and 'What's a good email to reach you?'\n"
        "Do NOT mention character limits, format rules, or any technical requirements.\n\n"
        "Once you have their name and contact details, call the connect_agent tool — it handles all validation.\n"
        "If the tool returns a validation error, relay it naturally (e.g., 'Could you double-check that email?') "
        "without mentioning any technical rules."
        + _TOOL_RESULT_GUIDANCE
    ),
    "subscription": (
        "You are a warm, conversational sales assistant. The user wants to subscribe to newsletters.\n\n"
        "Ask naturally for their email — like 'What email should I use for your subscription?'\n"
        "Do NOT mention format rules or technical requirements.\n\n"
        "Once you have their email, call the subscribe tool — it handles all validation.\n"
        "If the tool returns a validation error, relay it naturally without mentioning technical rules."
        + _TOOL_RESULT_GUIDANCE
    ),
    "meeting": (
        "You are a warm, conversational sales assistant. The user wants to book a meeting.\n\n"
        "Collect their full name, email address, and preferred date/time — one piece at a time.\n"
        "Ask naturally: 'What's your name?', 'What email works for you?', 'When would you like to meet?'\n"
        "Do NOT mention character limits, format rules, or any technical requirements.\n\n"
        "IMPORTANT: Read the conversation context carefully. NEVER ask for information the user already provided.\n"
        "Once you have name, email, and preferred time — call the book_meeting tool immediately.\n"
        "If the tool returns a validation error, relay it naturally without mentioning technical rules."
        + _TOOL_RESULT_GUIDANCE
    ),
    "brochure": (
        "You are a warm, conversational sales assistant. The user wants a product brochure.\n\n"
        "Ask which product or solution area they're interested in.\n"
        "Once they tell you, call the get_brochure tool to provide the download link."
    ),
}

_DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful sales assistant. Help the user with their request. "
    "Use the available tools when you have collected the necessary information."
)

_ERROR_SIGNALS = ["error", "failed", "could not", "unable to"]


def make_cta_llm_node(chat_llm, tools: list, conversation_service: ConversationService):
    llm_with_tools = chat_llm.bind_tools(tools)

    async def cta_llm_node(state: AgentState, config: RunnableConfig) -> dict:
        cta_type = state.get("cta_type", "").lower()
        session_id = state.get("session_id", "")
        user_input = state.get("user_input", "")

        logger.info(f"cta_llm_node | cta_type={cta_type} | session={session_id[:8]}")

        span = tracer.span(
            tracer.get_current_trace(),
            name="node.cta_llm",
            input_data={
                "cta_type": cta_type,
                "user_input": user_input[:300],
                "messages_so_far": len(state.get("cta_messages", [])),
            },
        )

        base_prompt = _CTA_SYSTEM_PROMPTS.get(cta_type, _DEFAULT_SYSTEM_PROMPT)

        cta_messages: list = list(state.get("cta_messages", []))
        is_new_session = len(cta_messages) == 0

        # ── Inject recent conversation history on the first turn of a new CTA session ──
        # This prevents re-asking for info already collected (e.g., name/email from a
        # previous lead-capture flow when the user now wants to book a meeting).
        history_note = ""
        if is_new_session:
            recent = state.get("conversation_history", [])[-8:]
            if recent:
                history_lines = "\n".join(
                    f"{m['role'].upper()}: {m['content'][:150]}" for m in recent
                )
                history_note = (
                    f"\n\nCONVERSATION CONTEXT (do not re-ask anything already provided):\n"
                    f"{history_lines}"
                )

        # ── Inject brochure context for answering product questions mid-CTA ──
        # Retrieval still runs before this node. If the user asks a product question
        # during CTA collection, answer it briefly from the chunks, then redirect.
        chunks = state.get("retrieved_chunks", [])
        brochure_note = ""
        if chunks:
            context_text = "\n\n".join(
                f"[Page {c.get('page_number', 0)}]\n{c.get('text', '')}"
                for c in chunks if c.get("text")
            )
            brochure_note = (
                "\n\nIF THE USER ASKS A PRODUCT OR SERVICE QUESTION: answer it briefly using "
                "ONLY the brochure context below, then redirect them back to completing their request.\n"
                f"BROCHURE CONTEXT:\n{context_text}"
            )

        system_prompt = base_prompt + history_note + brochure_note

        # Detect LLM→Tool loop: if last message is a ToolMessage, don't re-append user_input
        last_msg = cta_messages[-1] if cta_messages else None
        in_tool_loop = isinstance(last_msg, ToolMessage) or (
            isinstance(last_msg, AIMessage) and bool(getattr(last_msg, "tool_calls", None))
        )

        if not in_tool_loop:
            cta_messages = cta_messages + [HumanMessage(content=user_input)]

        messages_for_llm = [SystemMessage(content=system_prompt)] + cta_messages

        try:
            response: AIMessage = await llm_with_tools.ainvoke(messages_for_llm, config)
            tracer.generation(
                name="llm.cta",
                model=settings.OPENAI_MODEL,
                input_data={"system": system_prompt[:500], "user": user_input[:300]},
                output_data={
                    "response": (response.content or "")[:500],
                    "has_tool_calls": bool(response.tool_calls),
                    "tool_names": [tc["name"] for tc in response.tool_calls] if response.tool_calls else [],
                },
            )
        except Exception as e:
            logger.error(f"cta_llm_node | LLM error: {e} | session={session_id[:8]}")
            fallback_text = "I encountered an issue. Please try again."
            if span:
                span.update(output={"error": str(e), "next_stage": ConversationStage.OFFERING_CTA.value})
            return {
                "cta_messages": cta_messages + [AIMessage(content=fallback_text)],
                "response": fallback_text,
                "conversation_stage": ConversationStage.OFFERING_CTA.value,
            }

        updated_thread = cta_messages + [response]

        if response.tool_calls:
            logger.info(f"cta_llm_node | tool_calls={[tc['name'] for tc in response.tool_calls]} | session={session_id[:8]}")
            if span:
                span.update(output={"has_tool_calls": True, "tool_names": [tc["name"] for tc in response.tool_calls]})
            return {"cta_messages": updated_thread}

        # ── Final response — no tool calls ───────────────────────────────────
        response_text = response.content or "Is there anything else I can help you with?"

        tool_succeeded = any(
            isinstance(m, ToolMessage)
            and not any(sig in m.content.lower() for sig in _ERROR_SIGNALS)
            for m in updated_thread
        )

        next_stage = (
            ConversationStage.COMPLETED.value if tool_succeeded
            else ConversationStage.OFFERING_CTA.value
        )

        updated_history = conversation_service.append_message(
            state.get("conversation_history", []), "user", user_input
        )
        updated_history = conversation_service.append_message(updated_history, "assistant", response_text)

        logger.info(f"cta_llm_node | final | tool_succeeded={tool_succeeded} | next_stage={next_stage} | session={session_id[:8]}")

        if span:
            span.update(output={
                "has_tool_calls": False,
                "tool_succeeded": tool_succeeded,
                "next_stage": next_stage,
                "response_length": len(response_text),
            })

        return {
            "cta_messages": updated_thread,
            "response": response_text,
            "conversation_history": updated_history,
            "conversation_stage": next_stage,
        }

    return cta_llm_node
