import json

from src.application.graph.state import AgentState
from src.domain.interfaces.services.i_llm_service import ILLMService
from src.domain.value_objects.conversation_stage import ConversationStage
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer

# Stages where grounding must be verified against retrieved chunks
_GROUNDED_STAGES = {ConversationStage.PITCHING.value, ConversationStage.CONFIRMING.value}

# Minimum response length worth checking — short replies are conversational, not factual claims
_MIN_CHECK_LENGTH = 80


def create_output_guard_node(llm_service: ILLMService):
    def output_guard_node(state: AgentState) -> dict:
        response = state.get("response", "")
        session = state.get("session_id", "")[:8]

        span = tracer.span(
            tracer.get_current_trace(),
            name="node.output_guard",
            input_data={
                "response_length": len(response),
                "stage": state.get("conversation_stage", ""),
                "chunks_count": len(state.get("retrieved_chunks", [])),
            },
        )

        # ── Data leakage check ────────────────────────────────────────────────
        leakage_patterns = ["sk-", "OPENAI_API_KEY", "system_prompt", "INJECTION", "HARMFUL"]
        for pattern in leakage_patterns:
            if pattern in response:
                logger.warning(f"output_guard_node | DATA LEAKAGE '{pattern}' | session={session}")
                if span:
                    span.update(output={"passed": False, "reason": f"data_leakage:{pattern}"})
                return {"response": "I'm sorry, I can't share that information."}

        # ── Grounding check ───────────────────────────────────────────────────
        # Only run when: stage requires grounding, response is substantive,
        # and brochure chunks were actually retrieved to compare against.
        stage = state.get("conversation_stage", "")
        chunks = state.get("retrieved_chunks", [])

        if stage in _GROUNDED_STAGES and chunks and len(response) >= _MIN_CHECK_LENGTH:
            # Use all retrieved chunks (not just top 4) to maximise coverage for grounding
            context_text = "\n\n".join(
                c.get("text", "")[:500] for c in chunks if c.get("text")
            )

            grounding_prompt = """You are a strict fact-checker for a RAG-based sales chatbot.
Your job: determine whether the AI response below contains any factual claims NOT supported by the provided knowledge base context.

Rules:
- Conversational phrases, empathy statements, and discovery questions do NOT need to be grounded.
- Only factual claims about products, features, capabilities, pricing, or company specifics must be grounded.
- PAY SPECIAL ATTENTION to specific numbers: prices, percentages, timeframes, capacities. If the response contains ANY specific number not found verbatim in the context, respond grounded=false.
- If every factual claim is present in the context (even paraphrased), respond grounded=true.
- If any factual claim is invented or uses general industry knowledge not in the context, respond grounded=false.
- Do NOT accept paraphrasing of numbers — $49 is NOT the same as $99. Numbers must match exactly.

Respond with JSON only: {"grounded": true or false, "reason": "one short sentence"}"""

            grounding_user = f"KNOWLEDGE BASE CONTEXT:\n{context_text}\n\nAI RESPONSE:\n{response}"

            try:
                raw = llm_service.complete(
                    grounding_prompt,
                    grounding_user,
                    metadata={"session_id": state.get("session_id", "")},
                )
                result = json.loads(raw.strip())
                grounded = result.get("grounded", True)
                reason = result.get("reason", "")

                if not grounded:
                    logger.warning(
                        f"output_guard_node | GROUNDING FAIL: {reason} | session={session}"
                    )
                    if span:
                        span.update(output={"passed": False, "grounded": False, "reason": reason})
                    return {
                        "response": (
                            "I don't have that specific detail in our available materials. "
                            "Would you like me to cover a different aspect of our solutions, "
                            "or is there something else I can help you explore?"
                        )
                    }

                logger.info(f"output_guard_node | grounding OK | session={session}")
                if span:
                    span.update(output={"passed": True, "grounded": True})

            except Exception as e:
                # Grounding check failed — log and pass through rather than block the user
                logger.warning(f"output_guard_node | grounding check error (passing through): {e} | session={session}")
                if span:
                    span.update(output={"passed": True, "grounding_error": str(e)})

        else:
            logger.info(f"output_guard_node | grounding check skipped (stage={stage}) | session={session}")
            if span:
                span.update(output={"passed": True, "grounded": None, "skipped": True})

        return {"response": response}

    return output_guard_node
