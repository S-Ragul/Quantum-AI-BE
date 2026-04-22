import json

from langchain_core.runnables import RunnableConfig

from src.application.graph.state import AgentState
from src.domain.interfaces.services.i_llm_service import ILLMService
from src.domain.value_objects.conversation_stage import ConversationStage, CTA_ACTIVE_STAGES
from src.domain.value_objects.cta_type import CtaType
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer


_VALID_STAGES = {s.value for s in ConversationStage}
_VALID_CTA_TYPES = {t.value for t in CtaType} | {""}

_ROUTER_SYSTEM = """You are a conversation stage router for a B2B sales chatbot. Your job is to decide the next conversation stage and classify the user's intent.

Output ONLY valid JSON — no explanation, no markdown, just raw JSON:
{{"next_stage": "STAGE_NAME", "cta_type": "CTA_TYPE", "user_intent": "INTENT"}}

AVAILABLE STAGES (use exactly as written):
- DISCOVERY — Collect qualifying information before pitching. Ask about the user's use case, team size, and constraints. One question per turn.
- PITCHING — User is exploring, learning, asking product/feature questions, or describing their situation.
- CONFIRMING — User has explicitly expressed interest in OUR specific solution and a confirmation question has been asked. Stay here until they give an unambiguous yes/no.
- OFFERING_CTA — User has given a clear, explicit action request (book meeting, subscribe, get brochure, connect with agent).
- COMPLETED — A CTA action was fully completed (lead saved, meeting booked, subscription saved).

CTA_TYPES (set only when next_stage is OFFERING_CTA, otherwise use ""):
- conversation — user wants to speak with a sales agent or be contacted by the team
- meeting — user wants to book a meeting, call, appointment, or consultation
- subscription — user wants to subscribe to newsletters, updates, or alerts
- brochure — user wants to download or receive a brochure, PDF, or document

USER_INTENT (always set):
- direct — user is asking a specific question about a product, service, feature, use case, capability, or pricing; OR describing a specific business problem they want solved
- exploratory — user is being vague, expressing general interest, making small talk, or has not yet asked about anything specific

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRICT DECISION RULES — apply in order, first match wins
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

RULE 1 — After the greeting, start at DISCOVERY for vague/exploratory users, but go directly to PITCHING for direct questions.
  — If user_intent is "exploratory" (vague, general interest, small talk): start at DISCOVERY.
  — If user_intent is "direct" (specific question about a product, topic, feature, or pricing): go to PITCHING immediately, even on the very first message.

RULE 2 — DISCOVERY duration: qualify vague users before pitching, but never block direct questions.
  Move DISCOVERY → PITCHING when ANY of these are true:
  — user_intent is "direct" (user asks a specific question or names a specific topic) — move IMMEDIATELY regardless of discovery_turns
  — The user has described what they want to accomplish or what problem they need solved, AND discovery_turns >= 1
  — discovery_turns >= 2 (maximum two qualifying questions; don't over-qualify)
  STAY at DISCOVERY when:
  — user_intent is "exploratory" AND discovery_turns = 0 (vague/general message — ask one qualifying question before pitching)

RULE 3 — Pain statements and problem descriptions stay at PITCHING, NEVER advance to CONFIRMING.
  Examples that must stay at PITCHING:
  — "We're struggling with scaling" → PITCHING
  — "We have security concerns" → PITCHING
  — Any description of a challenge, problem, or current situation → PITCHING

RULE 4 — Questions always stay at the current stage. NEVER advance a stage because the user asked a question.

RULE 5 — Move to CONFIRMING ONLY when the user explicitly expresses interest in OUR specific solution.
  Examples that advance to CONFIRMING:
  — "This sounds exactly like what we need" → CONFIRMING
  — "I'm interested in your cloud services" → CONFIRMING
  — "That's what we're looking for" → CONFIRMING
  — "we will go with [plan/product]" → CONFIRMING (but wait for explicit action request before OFFERING_CTA)

  CONTEXT-AWARE advances — these also advance to CONFIRMING:
  — "I understand" / "I understand everything" / "makes sense" / "that's clear" / "that helps" when the bot has been explaining product features → CONFIRMING (user absorbed the pitch and is ready for next steps)
  — "sure" / "yes" / "okay" / "sounds good" / "please" when the MOST RECENT bot message contained an offer to connect ("Would it make sense to get connected?", "shall I connect you", "get you connected with our team") → CONFIRMING (user accepted the connection offer)

  DO NOT advance to CONFIRMING for short contextual answers to the bot's qualifying questions:
  — "yes", "no", "by third party", "manually", "about 10 people", "starting from scratch" — these are informational replies, NOT purchase intent.
  — Only advance to CONFIRMING when the user VOLUNTARILY expresses interest in the product, unprompted by a qualifying question.

RULE 6 — Move CONFIRMING → OFFERING_CTA ONLY when the user gives an explicit, unambiguous action request.
  The following MUST ALL be true:
    (a) Current stage is CONFIRMING (not PITCHING or earlier)
    (b) User's message contains a clear action verb: "connect me", "book", "schedule", "subscribe", "get brochure", "yes let's do it", "yes connect me", etc.
    (c) The action is unambiguous — NOT just acknowledgment words.

  STAYS AT CONFIRMING (do NOT advance) — these are acknowledgments, not action requests:
  — "okay" alone → CONFIRMING
  — "alright" alone → CONFIRMING
  — "sure" alone → CONFIRMING
  — "sounds good" → CONFIRMING
  — "ok" alone → CONFIRMING
  — "yes" alone → CONFIRMING (this is agreement or a contextual answer to a question, NOT an explicit action request)
  — "I see" → CONFIRMING
  — Any response to a price question → CONFIRMING (user is still evaluating)
  — "what will be the price" / "how much" → CONFIRMING (this is a question, not an action request; stay at CONFIRMING per Rule 4)

  ADVANCES TO OFFERING_CTA:
  — "yes, connect me with your team" → OFFERING_CTA, cta_type=conversation
  — "yes, let's connect" (at CONFIRMING with clear CTA context) → OFFERING_CTA, cta_type=conversation
  — "I'd like to book a meeting" → OFFERING_CTA, cta_type=meeting
  — "can I get a brochure?" → OFFERING_CTA, cta_type=brochure
  — "I want to subscribe" → OFFERING_CTA, cta_type=subscription
  — "let's do it" when bot just asked "Shall I connect you?" → OFFERING_CTA, cta_type=conversation

RULE 7 — Move back to PITCHING if user declines or changes direction from CONFIRMING.
  — "no thanks", "not right now", "I want to keep exploring" → PITCHING

RULE 8 — After COMPLETED, move to DISCOVERY when the user asks about something new.
  Reset to DISCOVERY to re-qualify the user's new interest area.

RULE 9 — When in doubt, stay at the current stage. Advancing too early loses the lead.
  If you cannot confidently apply Rules 1–8, return current_stage unchanged.

Current stage: {current_stage}
Discovery turns completed so far: {discovery_turns}"""

_ROUTER_USER = """Recent conversation (last 6 messages):
{history}

User's latest message: {user_input}

Determine the next stage. Reply with JSON only."""


def create_stage_router_node(llm_service: ILLMService):
    """Factory that returns the stage_router_node function with injected dependencies."""

    def stage_router_node(state: AgentState) -> dict:
        session = state.get("session_id", "")[:8]
        stage_str = state.get("conversation_stage", ConversationStage.GREETING.value)

        try:
            current_stage = ConversationStage(stage_str)
        except ValueError:
            current_stage = ConversationStage.GREETING

        # ── Bypass conditions ────────────────────────────────────────────────

        # 1. Greeting init — advance GREETING → DISCOVERY, no LLM needed.
        if state.get("trigger_type") == "greeting_init":
            logger.info(f"stage_router | greeting_init — GREETING → DISCOVERY | session={session}")
            return {
                "conversation_stage": ConversationStage.DISCOVERY.value,
                "user_intent": "exploratory",
            }

        # 2. CTA active stages — data collection in progress, no routing needed.
        if current_stage in CTA_ACTIVE_STAGES:
            logger.info(f"stage_router | bypass: CTA active stage={current_stage.value} | session={session}")
            return {}

        # 3. Topic switch pending — user is answering yes/no to a switch confirmation.
        if state.get("topic_switch_pending", False):
            logger.info(f"stage_router | bypass: topic_switch_pending | session={session}")
            return {}

        # 4. GREETING stage with a real user message (edge case: session resumed after expiry).
        if current_stage == ConversationStage.GREETING:
            logger.info(f"stage_router | GREETING (resumed) — advancing to DISCOVERY | session={session}")
            return {
                "conversation_stage": ConversationStage.DISCOVERY.value,
                "user_intent": "exploratory",
            }

        # ── Build conversation context ────────────────────────────────────────
        user_input = state.get("user_input", "")
        recent = state.get("conversation_history", [])[-6:]
        history_lines = (
            "\n".join(f"{m['role'].upper()}: {m['content'][:300]}" for m in recent)
            if recent else "(no prior conversation)"
        )
        discovery_turns = state.get("discovery_turns_completed", 0)

        span = tracer.span(
            tracer.get_current_trace(),
            name="node.stage_router",
            input_data={
                "current_stage": current_stage.value,
                "user_input": user_input[:300],
                "discovery_turns": discovery_turns,
            },
        )

        # ── LLM routing call ─────────────────────────────────────────────────
        system_prompt = _ROUTER_SYSTEM.format(
            current_stage=current_stage.value,
            discovery_turns=discovery_turns,
        )
        user_prompt = _ROUTER_USER.format(history=history_lines, user_input=user_input)

        try:
            raw = llm_service.complete(
                system_prompt,
                user_prompt,
                metadata={"session_id": state.get("session_id", ""), "node": "stage_router"},
            ).strip()

            # Strip markdown code fences if the LLM wraps the JSON
            if raw.startswith("```"):
                parts = raw.split("```")
                raw = parts[1] if len(parts) > 1 else raw
                if raw.startswith("json"):
                    raw = raw[4:].strip()

            decision = json.loads(raw)

        except Exception as e:
            logger.warning(
                f"stage_router | LLM/parse error: {e} — staying at {current_stage.value} | session={session}"
            )
            if span:
                span.update(output={"error": str(e), "next_stage": current_stage.value})
            return {}  # Fail-safe: no state change

        # ── Validate decision ────────────────────────────────────────────────
        next_stage_str = decision.get("next_stage", current_stage.value)
        cta_type_str = decision.get("cta_type", "")
        user_intent = decision.get("user_intent", "exploratory")

        if next_stage_str not in _VALID_STAGES:
            logger.warning(f"stage_router | invalid next_stage={next_stage_str!r} — ignoring | session={session}")
            if span:
                span.update(output={"error": f"invalid_stage:{next_stage_str}"})
            return {}

        if cta_type_str not in _VALID_CTA_TYPES:
            cta_type_str = ""

        # Only set cta_type when routing to OFFERING_CTA
        if next_stage_str != ConversationStage.OFFERING_CTA.value:
            cta_type_str = ""

        if user_intent not in ("direct", "exploratory"):
            user_intent = "exploratory"

        # ── Post-COMPLETED context reset ─────────────────────────────────────
        # When the user starts fresh after a completed CTA, reset topic context
        # so the next retrieval is not anchored to the old product brochure.
        result: dict = {"conversation_stage": next_stage_str, "user_intent": user_intent}

        if (
            current_stage == ConversationStage.COMPLETED
            and next_stage_str in (ConversationStage.DISCOVERY.value, ConversationStage.PITCHING.value)
        ):
            result["current_topic"] = ""
            result["topic_switch_pending"] = False
            result["pending_user_input"] = ""
            result["pending_chunks"] = []
            logger.info(f"stage_router | COMPLETED → {next_stage_str}: topic context reset | session={session}")

        if cta_type_str:
            result["cta_type"] = cta_type_str

        # Reset CTA message history when first entering an OFFERING_CTA flow
        if next_stage_str == ConversationStage.OFFERING_CTA.value:
            result["cta_messages"] = []

        logger.info(
            f"stage_router | {current_stage.value} → {next_stage_str}"
            f" (cta={cta_type_str!r}, intent={user_intent}, discovery_turns={discovery_turns}) | session={session}"
        )

        if span:
            span.update(output={
                "next_stage": next_stage_str,
                "cta_type": cta_type_str,
                "user_intent": user_intent,
                "stage_changed": next_stage_str != current_stage.value,
                "discovery_turns": discovery_turns,
            })

        return result

    return stage_router_node
