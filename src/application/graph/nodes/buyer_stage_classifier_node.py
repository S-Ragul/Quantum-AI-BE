from src.application.graph.state import AgentState
from src.domain.value_objects.conversation_stage import ConversationStage, CTA_ACTIVE_STAGES
from src.infrastructure.observability.app_logger import logger

# ── Keyword shortcuts — avoid an LLM call for clear-cut signals ───────────────

# Bottom-of-funnel: user is ready to decide / buy
_BOFU_KW = [
    "price", "pricing", "cost", "costs", "how much", "subscription fee",
    "plan", "plans", "fee", "fees", "pay", "payment", "budget",
    "sla", "service level", "contract", "trial", "free trial",
    "demo", "book a demo", "quote", "custom quote", "onboard", "onboarding",
    "implement", "implementation", "deploy", "deployment", "go live",
    "buy", "purchase", "we're evaluating", "we are evaluating",
    "shortlisted", "shortlist", "our team needs", "our company needs",
    "timeline", "start date", "when can we",
]

# Middle-of-funnel: user is seriously evaluating
_MOFU_KW = [
    "integrate", "integration", "api", "how does", "compare", "comparison",
    "vs ", " vs ", "versus", "feature", "features", "capability", "capabilities",
    "support", "does it", "can it", "work with", "compatible", "compatibility",
    "case study", "example", "use case", "use cases", "how do you handle",
    "security", "compliance", "gdpr", "soc2", "uptime", "reliability",
    "scalab", "performance", "limit", "limits", "max", "maximum",
    "technical", "architecture", "workflow",
]

_SYSTEM_PROMPT = (
    "You are a B2B sales intent classifier. Given a user message and recent conversation, "
    "classify where the buyer is in the sales funnel.\n\n"
    "Reply with EXACTLY one word — no explanation, no punctuation:\n\n"
    "TOFU  — Awareness: broad questions, vague curiosity, just learning what exists.\n"
    "MOFU  — Consideration: evaluating seriously — specific features, integrations, comparisons, technical depth.\n"
    "BOFU  — Decision: close to buying — pricing, contracts, demos, timelines, SLAs, onboarding.\n\n"
    "Reply with only: TOFU, MOFU, or BOFU"
)


def create_buyer_stage_classifier_node(llm_service):
    def buyer_stage_classifier_node(state: AgentState) -> dict:
        # Greeting init is always TOFU — no real intent signal yet
        if state.get("trigger_type") == "greeting_init":
            return {"buyer_stage": "TOFU"}

        # During CTA data-collection stages, buyer stage is irrelevant — preserve existing
        stage_str = state.get("conversation_stage", "")
        try:
            if ConversationStage(stage_str) in CTA_ACTIVE_STAGES:
                return {"buyer_stage": state.get("buyer_stage", "TOFU")}
        except ValueError:
            pass

        user_input = state.get("user_input", "").strip()
        if not user_input:
            return {"buyer_stage": state.get("buyer_stage", "TOFU")}

        user_lower = user_input.lower()

        # Fast keyword shortcut — skip LLM call for unambiguous signals
        if any(kw in user_lower for kw in _BOFU_KW):
            logger.debug("buyer_stage_classifier | keyword shortcut → BOFU")
            return {"buyer_stage": "BOFU"}
        if any(kw in user_lower for kw in _MOFU_KW):
            logger.debug("buyer_stage_classifier | keyword shortcut → MOFU")
            return {"buyer_stage": "MOFU"}

        # LLM classification for ambiguous messages
        history = state.get("conversation_history", [])[-4:]
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content'][:200]}" for m in history
        )
        user_prompt = (
            f"Recent conversation:\n{history_text}\n\n"
            f"Latest user message: {user_input}"
        )

        try:
            result = llm_service.complete(
                _SYSTEM_PROMPT,
                user_prompt,
                metadata={"session_id": state.get("session_id", ""), "node": "buyer_stage_classifier"},
            ).strip().upper()
            buyer_stage = result if result in ("TOFU", "MOFU", "BOFU") else "TOFU"
        except Exception as exc:
            logger.warning(f"buyer_stage_classifier | LLM error: {exc!r} — keeping existing stage")
            buyer_stage = state.get("buyer_stage", "TOFU")

        logger.info(
            f"buyer_stage_classifier | {buyer_stage} | session={state.get('session_id', '')[:8]}"
        )
        return {"buyer_stage": buyer_stage}

    return buyer_stage_classifier_node
