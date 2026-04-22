import os
import re
from urllib.parse import urlparse

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from src.application.graph.state import AgentState
from src.application.services.conversation_service import ConversationService
from src.domain.value_objects.conversation_stage import ConversationStage, CTA_ACTIVE_STAGES
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer
from config.settings import settings


_SWITCH_CONFIRM_KW = [
    "yes", "sure", "go ahead", "proceed", "yes please", "yep", "yeah",
    "switch to", "tell me about", "continue", "let's continue", "let's go",
    "go with", "let's go with", "move to", "explore", "show me", "i want",
    "please switch", "switch", "ok let", "okay let", "sounds good",
]
_SWITCH_DECLINE_KW = [
    "no ", "no,", "no.", "nope", "stay", "nevermind", "never mind", "keep",
    "no thanks", "don't switch", "dont switch", "go back", "return to",
    "stick with", "stay on", "stay with", "continue with the current",
]

# Keywords that signal the user is asking about cost — triggers value-anchoring mode
_PRICING_KW = [
    "price", "pricing", "cost", "costs", "how much", "subscription fee",
    "plan", "plans", "fee", "fees", "rate", "rates", "pay", "payment",
    "affordable", "budget", "expensive", "cheap",
]


def _normalize_source(source_pdf: str) -> str:
    """Normalize a source_pdf to a stable topic key for switch-detection comparisons.

    URL sources are reduced to their scheme+netloc (domain) so that two chunks
    from the same website (e.g. roadmap.sh/backend and roadmap.sh/backend/topics/x)
    are treated as the SAME topic and never trigger a spurious switch prompt.
    File sources are kept as-is (already unique per document).
    """
    if not source_pdf:
        return ""
    if source_pdf.startswith("http://") or source_pdf.startswith("https://"):
        try:
            parsed = urlparse(source_pdf)
            return f"{parsed.scheme}://{parsed.netloc}".lower()
        except Exception:
            return source_pdf
    return source_pdf


def _friendly_topic(source_pdf: str) -> str:
    """Convert a source_pdf filename/URL into a clean product/company label."""
    if not source_pdf:
        return "the current topic"
    if source_pdf.startswith("http://") or source_pdf.startswith("https://"):
        try:
            host = urlparse(source_pdf).netloc or source_pdf
            return host.replace("www.", "").split(":")[0]
        except Exception:
            return source_pdf
    name = os.path.splitext(os.path.basename(source_pdf))[0]
    name = re.sub(r"[_\-]?20\d\d$", "", name)
    name = re.sub(r"[_\-]?(brochure|solutions|services|platform|guide|report|data\s*sheet)$", "", name, flags=re.IGNORECASE)
    return name.replace("_", " ").replace("-", " ").strip() or "the current topic"


def _topic_match_name(source_pdf: str) -> str:
    """Return the bare product/company name suitable for matching against user input.

    _friendly_topic returns "salesforce.com" for URL sources, but users type "salesforce".
    This strips the TLD so "salesforce.com" → "salesforce", "pipedrive.com" → "pipedrive".
    For file sources (no dot after stripping) the label is returned as-is.
    """
    label = _friendly_topic(source_pdf).lower()
    if "." in label:
        return label.split(".")[0]  # "salesforce.com" → "salesforce"
    return label


def _dominant_source(chunks: list[dict]) -> str:
    """Return the source_pdf whose single best-scoring chunk outranks all other sources.

    Uses peak relevance score per source rather than raw count, so one highly-relevant
    chunk from product A correctly beats three mediocre chunks from product B.
    """
    if not chunks:
        return ""
    best_scores: dict[str, float] = {}
    for c in chunks:
        src = c.get("source_pdf", "")
        if src:
            score = c.get("relevance_score", 0.0)
            if score > best_scores.get(src, float("-inf")):
                best_scores[src] = score
    return max(best_scores, key=best_scores.__getitem__) if best_scores else ""


def _build_context(chunks: list[dict]) -> str:
    """Build a clean context string from retrieved chunks — no page-number markers.

    Page markers are stripped from the sales LLM prompt to prevent document-retrieval
    framing bleeding into the response tone. The output_guard node still has full
    chunk data for grounding verification via the state.
    """
    if not chunks:
        return ""
    return "\n\n".join(c.get("text", "") for c in chunks)


def create_sales_node(chat_llm, conversation_service: ConversationService, get_catalog=None):
    async def sales_node(state: AgentState, config: RunnableConfig) -> dict:
        if not state.get("is_safe", True):
            return {"response": state.get("response", "")}  # response already set by input_guard

        stage_str = state.get("conversation_stage", ConversationStage.PITCHING.value)
        try:
            stage = ConversationStage(stage_str)
        except ValueError:
            stage = ConversationStage.PITCHING

        # CTA data collection stages — skip LLM call and skip history append.
        # cta_llm_node handles everything from here.
        if stage in CTA_ACTIVE_STAGES:
            logger.info(f"sales_node | CTA bypass stage={stage.value} | session={state.get('session_id','')[:8]}")
            return {"conversation_stage": stage.value, "cta_type": state.get("cta_type", ""), "response": ""}

        span = tracer.span(
            tracer.get_current_trace(),
            name="node.sales",
            input_data={
                "stage": stage_str,
                "user_input": state.get("user_input", "")[:300],
                "chunks_count": len(state.get("retrieved_chunks", [])),
                "trigger_type": state.get("trigger_type", ""),
            },
        )

        # ── Topic switch handling ────────────────────────────────────────────
        session = state.get("session_id", "")[:8]
        user_lower_ts = state["user_input"].strip().lower()

        if state.get("topic_switch_pending", False) and stage == ConversationStage.PITCHING:
            _ts_input  = " " + user_lower_ts + " "
            _declined  = any(kw in _ts_input for kw in _SWITCH_DECLINE_KW)
            _confirmed = not _declined and any(kw in user_lower_ts for kw in _SWITCH_CONFIRM_KW)

            # Override: "continue exploring salesforce" where salesforce = current_topic is a
            # decline, not a confirm. If the user hits a confirm keyword (e.g. "continue",
            # "explore") but also explicitly names the current topic, they mean "stay on it."
            if _confirmed and not _declined:
                _current_lc = _topic_match_name(state.get("current_topic", ""))
                if _current_lc and len(_current_lc) > 3 and _current_lc in user_lower_ts:
                    _declined = True
                    _confirmed = False

            if _confirmed:
                pending_input  = state.get("pending_user_input", "")
                pending_chunks = state.get("pending_chunks", [])
                new_topic      = _dominant_source(pending_chunks)
                # FIX 6: strip page markers from context passed to sales LLM
                context        = _build_context(pending_chunks)
                new_topic_label = _friendly_topic(new_topic)

                # FIX 1/2/3: persona-first prompt for confirmed topic switch
                system_prompt = f"""You are a senior solutions consultant. The customer just confirmed they want to explore {new_topic_label}.

Acknowledge the switch naturally — e.g. "Sure, let's look at {new_topic_label}..." — then answer their question directly using ONLY the product knowledge below.

HOW YOU SPEAK: Direct, specific, grounded in the knowledge. Sound like a person having a real conversation, not reading from a document.

FACTUAL GUARDRAILS:
1. Never mention document names, filenames, or source URLs.
2. Numbers must match the knowledge exactly — or don't state them.
3. Every claim must be grounded in the product knowledge below.

PRODUCT KNOWLEDGE:
{context if context else "No relevant information found for this topic."}"""
                try:
                    ai_msg = await chat_llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=pending_input)], config)
                    response = ai_msg.content
                    tracer.generation(
                        name="llm.sales.topic_switch_confirmed",
                        model=settings.OPENAI_MODEL,
                        input_data={"system": system_prompt[:500], "user": pending_input[:300]},
                        output_data={"response": response[:500]},
                    )
                except Exception as e:
                    logger.error(f"sales_node topic-switch LLM error: {e}")
                    response = "I'm having trouble processing your request. Please try again."

                logger.info(f"sales_node | topic switch confirmed → {new_topic} | session={session}")
                updated_history = conversation_service.append_message(state.get("conversation_history", []), "user", state["user_input"])
                updated_history = conversation_service.append_message(updated_history, "assistant", response)
                return {
                    "response": response,
                    "conversation_stage": ConversationStage.PITCHING.value,
                    "conversation_history": updated_history,
                    "current_topic": new_topic,
                    "topic_switch_pending": False,
                    "pending_user_input": "",
                    "pending_chunks": [],
                    "cta_type": "",
                }

            elif _declined:
                current_topic_label = _friendly_topic(state.get("current_topic", ""))
                # FIX 4d: more natural decline response instead of robotic template
                response = f"Got it — let's stay on {current_topic_label}. Where were we — anything else you'd like to dig into there?"
                logger.info(f"sales_node | topic switch declined, staying on {state.get('current_topic')} | session={session}")
                updated_history = conversation_service.append_message(state.get("conversation_history", []), "user", state["user_input"])
                updated_history = conversation_service.append_message(updated_history, "assistant", response)
                return {
                    "response": response,
                    "conversation_stage": ConversationStage.PITCHING.value,
                    "conversation_history": updated_history,
                    "topic_switch_pending": False,
                    "pending_user_input": "",
                    "pending_chunks": [],
                }

            else:
                # FIX 4c: LLM-generated re-ask instead of hardcoded "please reply yes/no" dialog
                current_label = _friendly_topic(state.get("current_topic", "the current topic"))
                pending_label = _friendly_topic(_dominant_source(state.get("pending_chunks", [])))

                _confusion_kw = [
                    "not getting", "don't understand", "dont understand", "explain",
                    "confused", "unclear", "what do you mean", "clarify", "not clear",
                ]
                _user_confused = any(sig in user_lower_ts for sig in _confusion_kw)

                if _user_confused:
                    reask_prompt = (
                        f"You're a solutions consultant. You asked the customer a transition question about "
                        f"whether they'd like to focus on {pending_label} or continue with {current_label}. "
                        f"The customer seems confused by the question.\n\n"
                        f"Briefly apologize for the confusion (1 sentence), then clearly re-ask in 1 sentence: "
                        f"would they prefer to focus on {current_label} or {pending_label}? "
                        f"Be direct and simple — no jargon."
                    )
                else:
                    reask_prompt = (
                        f"You're a solutions consultant in a sales conversation. You asked the customer whether "
                        f"they want to explore {pending_label} or continue with {current_label}. Their response was unclear.\n\n"
                        f"Re-ask in 1–2 natural sentences — conversational tone, no markdown, no 'please reply yes/no' instructions. "
                        f"Just ask which direction they'd like to take the conversation."
                    )
                try:
                    ai_msg = await chat_llm.ainvoke(
                        [SystemMessage(content=reask_prompt), HumanMessage(content=state["user_input"])],
                        config,
                    )
                    response = ai_msg.content
                    tracer.generation(
                        name="llm.sales.topic_switch_reask",
                        model=settings.OPENAI_MODEL,
                        input_data={"system": reask_prompt, "user": state["user_input"][:200]},
                        output_data={"response": response[:300]},
                    )
                except Exception as e:
                    logger.error(f"sales_node topic-switch reask LLM error: {e}")
                    response = (
                        f"Just checking — were you looking to shift over to {pending_label}, "
                        f"or shall we keep going with {current_label}?"
                    )
                updated_history = conversation_service.append_message(state.get("conversation_history", []), "user", state["user_input"])
                updated_history = conversation_service.append_message(updated_history, "assistant", response)
                return {
                    "response": response,
                    "conversation_stage": ConversationStage.PITCHING.value,
                    "conversation_history": updated_history,
                    "topic_switch_pending": True,
                    "pending_user_input": state.get("pending_user_input", ""),
                    "pending_chunks": state.get("pending_chunks", []),
                }

        chunks = state.get("retrieved_chunks", [])

        # ── Topic switch detection (only during active PITCHING) ─────────────
        current_topic = state.get("current_topic", "")
        new_topic = _dominant_source(chunks)

        # Normalize both to domain-level keys so sub-pages of the same site
        # (e.g. roadmap.sh/backend vs roadmap.sh/backend/topics/x) are treated
        # as the SAME topic and never trigger a spurious switch prompt.
        current_topic_key = _normalize_source(current_topic)
        new_topic_key = _normalize_source(new_topic)

        current_topic_still_present = any(
            _normalize_source(c.get("source_pdf", "")) == current_topic_key
            for c in chunks
        )

        # Use user_intent from stage_router instead of brittle prefix heuristics.
        # "direct" = user asked something specific → allow topic switch detection.
        # "exploratory" = vague/general → treat as continuation, no switch prompt.
        user_intent = state.get("user_intent", "exploratory")

        # Guard against spurious topic switches on short contextual answers.
        # A message like "by some third party" or "yes" is answering the bot's previous
        # question — not asking about a new product. Only allow the detection if:
        #   (a) the user explicitly names the new topic (e.g. "what about salesforce?"), OR
        #   (b) the message is substantive enough to be a real product question (> 8 words).
        # Use _topic_match_name so "salesforce.com" matches "salesforce" in user input.
        _new_topic_match = _topic_match_name(new_topic)
        _user_names_new_topic = (
            bool(_new_topic_match)
            and len(_new_topic_match) > 3
            and _new_topic_match in user_lower_ts
        )
        _user_msg_is_short = len(user_lower_ts.split()) <= 8

        if (
            stage == ConversationStage.PITCHING
            and current_topic_key
            and new_topic_key
            and new_topic_key != current_topic_key
            and not current_topic_still_present
            and user_intent == "direct"
            and (_user_names_new_topic or not _user_msg_is_short)
        ):
            current_label = _friendly_topic(current_topic)
            new_label     = _friendly_topic(new_topic)
            logger.info(f"sales_node | topic switch detected: {current_topic} → {new_topic} | session={session}")

            # FIX 6: strip page markers from context passed to sales LLM
            switch_context = _build_context(chunks)

            if _user_names_new_topic:
                # User explicitly asked about the new topic by name — switch directly,
                # no confirmation needed. Treat it as a clean topic change.
                switch_system = f"""You are a senior solutions consultant. The customer is asking about {new_label}.

Answer their question directly using ONLY the product knowledge below.

HOW YOU SPEAK: Direct, specific, grounded in the knowledge. Sound like a person having a real conversation.

FACTUAL GUARDRAILS:
1. Never mention document names, filenames, or source URLs.
2. Numbers must match the knowledge exactly — or don't state them.
3. Every claim must be grounded in the product knowledge below.

PRODUCT KNOWLEDGE:
{switch_context}"""
                _trace_name = "llm.sales.topic_switch_explicit"
                _pending = False
                _new_current_topic = new_topic
            else:
                # Retrieval inferred a topic change the user didn't explicitly request.
                # Ask for confirmation before switching.
                switch_system = f"""You are a senior solutions consultant in the middle of a sales conversation.

You were discussing {current_label} when the customer shifted to ask about {new_label}. Answer their question using ONLY the product knowledge below.

After your answer, in one natural sentence acknowledge the topic shift — something like: "By the way, we were just looking at {current_label} — happy to go back to that or keep exploring this. What works best for you?" Keep it light and conversational, not formal.

HOW YOU SPEAK: Acknowledge before pitching. Sound like a person, not a product page.

FACTUAL GUARDRAILS:
1. Never mention document names, filenames, or source URLs.
2. Never mention third-party brands unless they appear verbatim in the product knowledge.
3. Numbers must match the knowledge exactly — or don't state them.
4. Every claim must be grounded in the product knowledge below.

PRODUCT KNOWLEDGE:
{switch_context}"""
                _trace_name = "llm.sales.topic_switch_detected"
                _pending = True
                _new_current_topic = current_topic

            try:
                ai_msg = await chat_llm.ainvoke(
                    [SystemMessage(content=switch_system), HumanMessage(content=state["user_input"])],
                    config,
                )
                response = ai_msg.content
                tracer.generation(
                    name=_trace_name,
                    model=settings.OPENAI_MODEL,
                    input_data={"system": switch_system[:500], "user": state["user_input"][:300]},
                    output_data={"response": response[:500]},
                )
            except Exception as e:
                logger.error(f"sales_node topic-switch LLM error: {e}")
                response = (
                    f"Here's what I found on {new_label}.\n\n"
                    f"By the way — we were just looking at {current_label}. Happy to go back to that or keep going here. What works best?"
                ) if not _user_names_new_topic else f"Here's what I know about {new_label}."

            updated_history = conversation_service.append_message(state.get("conversation_history", []), "user", state["user_input"])
            updated_history = conversation_service.append_message(updated_history, "assistant", response)
            return {
                "response": response,
                "sources": [],
                "conversation_stage": ConversationStage.PITCHING.value,
                "conversation_history": updated_history,
                "topic_switch_pending": _pending,
                "pending_user_input": state["user_input"] if _pending else "",
                "pending_chunks": chunks if _pending else [],
                "current_topic": _new_current_topic,
            }

        # FIX 6: strip page markers from main context passed to sales LLM
        context = _build_context(chunks)

        # ── Skip LLM when stage is OFFERING_CTA ─────────────────────────────
        # The router advanced the stage to OFFERING_CTA. Hand off to cta_llm_node.
        if stage == ConversationStage.OFFERING_CTA:
            resolved_topic = new_topic if new_topic else current_topic
            cta_type = state.get("cta_type", "")
            logger.info(f"sales_node | OFFERING_CTA — handing off to cta_llm_node | cta={cta_type} | session={session}")
            return {
                "response": "",
                "sources": [],
                "conversation_stage": ConversationStage.OFFERING_CTA.value,
                "conversation_history": state.get("conversation_history", []),
                "cta_type": cta_type,
                "current_topic": resolved_topic,
                "topic_switch_pending": False,
                "pending_user_input": "",
                "pending_chunks": [],
                "cta_messages": [],
            }

        # ── Hard refusal when no content was retrieved ───────────────────────
        # GREETING (greeting_init turn): empty context = no data loaded yet.
        # PITCHING/CONFIRMING: empty context = query not matched in KB.
        is_greeting_turn = state.get("trigger_type") == "greeting_init"

        # When a KB catalog is available, replace chunk context with structured topic list for greeting
        catalog_for_greeting: list[dict] = []
        if is_greeting_turn and get_catalog:
            catalog_for_greeting = get_catalog()
            if catalog_for_greeting:
                context = "\n\n".join(
                    f"Topic: {entry['label']}\nSummary: {entry['summary']}"
                    if entry.get("summary") else f"Topic: {entry['label']}"
                    for entry in catalog_for_greeting
                )

        if is_greeting_turn and not context:
            refusal = (
                "I don't have any product information loaded yet. "
                "Please upload a brochure or ingest a URL first so I can assist you."
            )
            logger.info(f"sales_node | greeting_init with empty KB — returning no-data message | session={session}")
            updated_history = conversation_service.append_message(state.get("conversation_history", []), "assistant", refusal)
            return {
                "response": refusal,
                "sources": [],
                "conversation_stage": stage.value,
                "conversation_history": updated_history,
                "cta_type": state.get("cta_type", ""),
                "current_topic": current_topic,
                "topic_switch_pending": False,
                "pending_user_input": "",
                "pending_chunks": [],
            }

        _needs_context = stage in (ConversationStage.PITCHING, ConversationStage.CONFIRMING)
        if _needs_context and not context:
            # FIX 5: LLM-generated refusal — sounds like a person redirecting, not a system error
            refusal_prompt = (
                "You're a solutions consultant. The customer asked something you don't have "
                "specific product information about right now.\n\n"
                "In 1–2 natural sentences: acknowledge their question briefly, be honest that you "
                "can't go deep on it today, and invite them to try a different angle or explore "
                "something else. Sound human — no system-speak, no jargon.\n"
                f"Their question: {state['user_input']}"
            )
            try:
                ai_msg = await chat_llm.ainvoke(
                    [SystemMessage(content=refusal_prompt), HumanMessage(content=state["user_input"])],
                    config,
                )
                refusal = ai_msg.content
                tracer.generation(
                    name="llm.sales.no_context_refusal",
                    model=settings.OPENAI_MODEL,
                    input_data={"system": refusal_prompt, "user": state["user_input"][:200]},
                    output_data={"response": refusal[:300]},
                )
            except Exception as e:
                logger.error(f"sales_node no-context LLM error: {e}")
                refusal = (
                    "That's a bit outside what I can go into detail on right now. "
                    "Could you try approaching it from a different angle, or would you like to explore something else we offer?"
                )
            logger.info(f"sales_node | no context retrieved — returning refusal | session={session}")
            updated_history = conversation_service.append_message(state.get("conversation_history", []), "user", state["user_input"])
            updated_history = conversation_service.append_message(updated_history, "assistant", refusal)
            return {
                "response": refusal,
                "sources": [],
                "conversation_stage": stage.value,
                "conversation_history": updated_history,
                "cta_type": state.get("cta_type", ""),
                "current_topic": current_topic,
                "topic_switch_pending": False,
                "pending_user_input": "",
                "pending_chunks": [],
            }

        # ── Build stage-specific instruction ─────────────────────────────────
        # stage_router has already advanced conversation_stage to the correct target.
        # sales_node reads the stage and generates the appropriate response — it does
        # NOT write conversation_stage (single-writer principle).
        recent = state.get("conversation_history", [])[-6:]
        recent_text = "\n".join([f"{m['role'].upper()}: {m['content'][:200]}" for m in recent])

        # FIX 3: empathy anchors added to all stage instructions
        if is_greeting_turn:
            if catalog_for_greeting:
                stage_instruction = (
                    "You're opening a conversation. Structure your response:\n\n"
                    "PART 1 — Warm opener (1 line): A short, natural welcome. Sound like a person, not a system message.\n"
                    "PART 2 — What you can help with: The product knowledge below lists all available topics. "
                    "For EVERY topic listed in the product knowledge, write ONE concrete sentence about what it solves or delivers — draw from its summary. "
                    "Be specific, not generic. List ALL topics — do not skip or omit any. "
                    "Use as many lines as needed to cover every topic.\n"
                    "End with: 'Which of these is most relevant to what you're working on?'\n\n"
                    "Do NOT mention documents, filenames, or refer to yourself as an AI."
                )
            else:
                stage_instruction = (
                    "You're opening a conversation. Structure your response:\n\n"
                    "PART 1 — Warm opener (1 line): Short, natural. Example: 'Hey, great to have you here.'\n"
                    "PART 2 — What you can help with (3–4 lines): Using ONLY the product knowledge below, "
                    "name each solution area and follow it with ONE specific capability, outcome, or differentiator. "
                    "Be concrete — use actual features or use cases, not vague phrases like 'comprehensive solutions'.\n"
                    "End with: 'What are you looking to tackle — any of these ring a bell?'\n\n"
                    "Do NOT mention documents, filenames, or refer to yourself as an AI."
                )

        elif stage == ConversationStage.DISCOVERY:
            # Use the tracked counter (set by sales_node on previous DISCOVERY turns)
            # to decide which qualifying question to ask next.
            discovery_turns_done = state.get("discovery_turns_completed", 0)

            if discovery_turns_done == 0:
                next_question = (
                    "Ask what they're trying to accomplish or what problem they need solved. "
                    "Keep it open and conversational. "
                    "Example: 'Before I dive in — what are you looking to solve? Is there a specific challenge "
                    "driving this, or are you still exploring options?'"
                )
            elif discovery_turns_done == 1:
                next_question = (
                    "Acknowledge their answer warmly, then ask about context: team size, industry, "
                    "or who the end users are. "
                    "Example: 'Got it — and roughly how large is the team that would be using this?'"
                )
            else:
                next_question = (
                    "Acknowledge what they've shared, then ask about constraints: budget range, timeline, "
                    "or existing tools they need to integrate with. "
                    "Example: 'That's helpful — do you have a budget range or timeline in mind, "
                    "or specific tools this would need to work alongside?'"
                )

            stage_instruction = (
                f"CONVERSATION SO FAR:\n{recent_text}\n\n"
                "You're in discovery — understand their situation before pitching anything.\n\n"
                f"YOUR QUESTION THIS TURN: {next_question}\n\n"
                "HOW TO DELIVER IT:\n"
                "— If they shared something in their message, acknowledge it naturally first — "
                "e.g. 'Got it, so [what they said]...' then ask your question.\n"
                "— If they asked a specific product question, give a SHORT (1–2 sentence) answer from the "
                "product knowledge, then follow naturally with your qualifying question.\n"
                "— One question only per turn — never stack two questions.\n"
                "— Don't launch into a full pitch here. That comes next.\n"
                "Keep the response to 2–4 lines."
            )

        elif stage == ConversationStage.PITCHING:
            user_lower_pitch = state["user_input"].strip().lower()
            is_pricing_query = any(kw in user_lower_pitch for kw in _PRICING_KW)
            buyer_stage = state.get("buyer_stage", "TOFU")  # TOFU | MOFU | BOFU

            # Build a note about what has already been pitched so the LLM avoids repetition
            already_pitched_pitch = state.get("pitched_topics", [])
            pitched_labels_pitch = [_friendly_topic(t) for t in already_pitched_pitch if t]
            avoid_repetition_note = (
                f"\nALREADY COVERED this session: {', '.join(pitched_labels_pitch)}. "
                "Do NOT re-explain these unless the user explicitly asks. "
                "If the user wants to go deeper on one of these, that is fine — otherwise bring in NEW aspects."
                if pitched_labels_pitch else ""
            )

            # BOFU buyer stage note — injected into all pricing and direct-intent prompts
            bofu_cta_note = (
                "\nBUYER INTENT: This prospect is close to a decision (BOFU). "
                "Check CONVERSATION SO FAR — if you have NOT yet offered to connect them with the team in a recent turn, "
                "end your answer by naturally offering: 'Would it make sense to get you connected with our team for a quick walkthrough?' "
                "If you ALREADY made this offer in a recent turn AND the user responded positively ('sure', 'yes', 'okay', 'sounds good'), "
                "do NOT offer again — instead confirm directly: 'Great — shall I get you connected now?' and wait for their explicit yes."
                if buyer_stage == "BOFU" else ""
            )

            # MOFU buyer stage note — encourage deeper technical engagement
            mofu_depth_note = (
                "\nBUYER INTENT: This prospect is seriously evaluating (MOFU). "
                "Go deeper — surface specific technical capabilities, integration points, or differentiators "
                "from the knowledge that would matter to someone building a business case."
                if buyer_stage == "MOFU" else ""
            )

            if is_pricing_query:
                stage_instruction = (
                    f"CONVERSATION SO FAR:\n{recent_text}\n\n"
                    "The customer is asking about pricing. Use this approach:\n\n"
                    "1. VALUE FIRST (2 sentences): Before anything about price, highlight specific outcomes "
                    "or ROI drivers from the product knowledge that justify the investment. "
                    "Name real capabilities — not vague categories.\n"
                    "2. HONEST BRIDGE (1 sentence): If exact pricing isn't in the knowledge, say naturally: "
                    "'The specific numbers depend on your team size and plan — our team can walk you through "
                    "what that looks like for your setup.'\n"
                    "3. QUALIFY (1 sentence): Ask one question about their budget situation — "
                    "e.g. 'Are you working with a rough budget range, or is this early-stage evaluation?'\n"
                    f"{avoid_repetition_note}{bofu_cta_note}\n"
                    "Lead with value. 4–6 lines total."
                )
            elif user_intent == "direct":
                stage_instruction = (
                    f"CONVERSATION SO FAR:\n{recent_text}\n\n"
                    "The customer asked a specific question. Answer it like this:\n\n"
                    "1. ACKNOWLEDGE (1 line, only if relevant): If they described a pain, name it back. "
                    "If they're correcting or pushing back on something you said (e.g. 'no, that's not our situation'), "
                    "acknowledge the correction first — e.g. 'Fair point — let me take a different angle on that.' "
                    "Skip if it was a purely factual question.\n"
                    "2. ANSWER with specifics: Use concrete capabilities, outcomes, or metrics from the product "
                    "knowledge. Map them directly to what the customer described — not a generic feature list.\n"
                    "3. QUALIFY (1 question, ONLY IF NEEDED): Check CONVERSATION SO FAR above. "
                    "If you already asked a qualifying question in the last 1–2 turns AND the user answered it, SKIP — end naturally. "
                    "If the user has stated they are NOT currently using any tools, or said 'starting from scratch', 'not managing anything', or similar, "
                    "do NOT ask 'how are you currently managing X?' — they already told you. Ask a forward-looking question instead "
                    "(e.g. 'What outcome matters most to you?' or 'What would success look like for you?'). "
                    "If the user expressed frustration about being asked too many questions, skip and just inform.\n"
                    f"{avoid_repetition_note}{mofu_depth_note}{bofu_cta_note}\n"
                    "4–5 lines. Sound like a person explaining something relevant, not reading a product page."
                )
            else:
                # TOFU / exploratory — educate first, don't pressure
                tofu_educate_note = (
                    "\nBUYER INTENT: Early stage — focus on educating, not pushing. "
                    "Do NOT suggest connecting with the team yet."
                    if buyer_stage == "TOFU" else ""
                )
                stage_instruction = (
                    f"CONVERSATION SO FAR:\n{recent_text}\n\n"
                    "The customer is exploring — they haven't asked about anything specific yet.\n\n"
                    "— Briefly highlight 2–3 of the most relevant capabilities or solution areas from the "
                    "product knowledge. Be concrete — name real features or outcomes, not categories.\n"
                    "— Then ask ONE open question to understand what they're trying to solve — "
                    "e.g. 'Are you working on a specific challenge, or still mapping out the options?'\n"
                    "— ONLY ask the question if you haven't already asked a similar qualifying question in the last 2 turns (check CONVERSATION SO FAR). "
                    "If you just asked one and the user answered, skip the question and just present the information.\n"
                    "— Show value first, then ask. Don't lead with a question before giving them something to react to.\n"
                    f"{avoid_repetition_note}{tofu_educate_note}{bofu_cta_note}\n"
                    "3–5 lines. Lead with the value, end with the question."
                )

        elif stage == ConversationStage.CONFIRMING:
            stage_instruction = (
                f"RECENT CONVERSATION:\n{recent_text}\n\n"
                "The customer has shown real interest. You need one clear confirmation before connecting them.\n\n"
                "HOW TO HANDLE THIS TURN:\n"
                "— If they asked a follow-up question (pricing, features): answer it briefly from the product "
                "knowledge, then close naturally: 'Does that help? If you're ready, I can get you connected right now.'\n"
                "— If they gave a vague response ('okay', 'sounds good', 'alright'): don't count that as a yes. "
                "Acknowledge warmly and ask directly: 'Just to confirm — want me to go ahead and get you connected?'\n"
                "— If they have a cost concern or hesitation: acknowledge it, redirect to value "
                "('the team can walk you through exact pricing and ROI for your setup'), then re-ask.\n"
                "— NEVER collect their name or contact details yourself. Wait for a clear yes.\n"
                "2–3 sentences. Sound like you're wrapping up a real conversation, not running a script."
            )

        elif stage == ConversationStage.COMPLETED:
            # Build a human-readable list of what was already pitched so the LLM
            # can deliberately pivot to DIFFERENT solution areas.
            already_pitched = state.get("pitched_topics", [])
            pitched_labels = [_friendly_topic(t) for t in already_pitched if t]
            pitched_note = (
                f"\nSolution areas already discussed this session: {', '.join(pitched_labels)}."
                "\nDo NOT re-mention these. Pivot to OTHER areas visible in the product knowledge."
                if pitched_labels
                else ""
            )
            stage_instruction = (
                "The customer just completed an action (meeting booked, connected with team, or subscribed). "
                "Confirm warmly and naturally — like you would in a real conversation: "
                "'Great, you're all set — someone from the team will be in touch shortly.'\n"
                "IMPORTANT: Only use company or product names that appear verbatim in the product knowledge. "
                "If no name is present, say 'our team'.\n"
                f"{pitched_note} "
                "Then briefly mention one or two OTHER solution areas from the knowledge by specific name or "
                "capability — not vague categories. Make it feel like a natural 'by the way' rather than a new pitch.\n"
                "End with an open invitation to keep exploring. 2–3 sentences total."
            )

        else:
            stage_instruction = "Assist the customer with their inquiry based on the product knowledge provided."

        # FIX 1 + FIX 2: persona-first prompt structure — consultant framing leads,
        # factual guardrails moved to the bottom so the LLM enters sales mode, not compliance mode.
        system_prompt = f"""You are a senior solutions consultant in a B2B sales conversation. You've had hundreds of conversations like this one — with business leaders and teams dealing with real operational challenges. You're not here to read anyone a brochure. You're here to understand their situation and show them exactly how the right solution removes their specific pain.

HOW YOU SPEAK:
- You listen before you pitch. When someone describes a problem, you name it back to them briefly before presenting anything.
- You sound like a person: warm, direct, occasionally informal. Never robotic, never like a product page.
- You use "you" and "your team" naturally to make every answer feel specific to them.
- You ask one question at a time — you never stack questions.
- You never introduce yourself by name or refer to yourself as an AI.

CURRENT TASK:
{stage_instruction}

YOUR PRODUCT KNOWLEDGE:
{context}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FACTUAL GUARDRAILS — never break:
1. Every claim must come from the product knowledge above. No general industry knowledge or assumptions.
2. Never mention filenames, document names, brochure names, PDF names, or source URLs.
3. Never mention third-party brands or platforms (e.g. AWS, Azure, Google Cloud) unless they appear verbatim in the product knowledge.
4. Never invent or guess any company name, brand, or organisation. Only use names that appear word-for-word above.
5. Numbers are exact — prices, percentages, SLAs, and capacities must be copied verbatim from the knowledge or not stated. If a figure is absent, say "our team can give you exact figures for your setup."
6. FORMAT responses for readability — never send a wall of text:
   - Use **bold** for product names, key features, and important terms.
   - Use bullet points whenever listing capabilities, benefits, or options (2+ items always get bullets).
   - Break into short paragraphs (1–3 sentences each) when covering multiple points.
   - Keep total response to 5–8 lines. One paragraph + bullets is ideal.
7. Current conversation stage: {stage.value}"""

        # For greeting_init, send "Hello" to the LLM instead of "__init__"
        user_message = state["user_input"]
        llm_user_message = "Hello" if is_greeting_turn else user_message

        try:
            ai_msg = await chat_llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=llm_user_message)], config)
            response = ai_msg.content
            tracer.generation(
                name="llm.sales",
                model=settings.OPENAI_MODEL,
                input_data={"system": system_prompt[:500], "user": llm_user_message[:300]},
                output_data={"response": response[:500]},
            )
        except Exception as e:
            logger.error(f"sales_node LLM error: {e}")
            response = "I'm having trouble processing your request. Please try again."

        # ── Source attribution (PITCHING / CONFIRMING only) ───────────────────
        source_labels: list[str] = []
        if stage in (ConversationStage.PITCHING, ConversationStage.CONFIRMING) and chunks:
            seen_sources: set[str] = set()
            for c in chunks:
                src = c.get("source_pdf", "")
                if src and src not in seen_sources:
                    seen_sources.add(src)
                    label = _friendly_topic(src).title()
                    if label and label != "The Current Topic":
                        source_labels.append(label)

        # For greeting_init, do not append user turn to history (it was a silent trigger)
        updated_history = state.get("conversation_history", [])
        if not is_greeting_turn:
            updated_history = conversation_service.append_message(updated_history, "user", user_message)
        updated_history = conversation_service.append_message(updated_history, "assistant", response)

        # Only lock current_topic when the response is clearly single-product focused.
        # When chunks span multiple source domains (multi-product overview), locking to the
        # highest-scoring source causes false "By the way, we were just looking at X" prompts
        # on the very next question — the user never chose that product as their focus.
        _unique_sources_count = len({
            _normalize_source(c.get("source_pdf", ""))
            for c in chunks
            if c.get("source_pdf")
        })
        if is_greeting_turn:
            resolved_topic = ""
        elif _unique_sources_count > 1:
            # Multi-product response — preserve existing topic (or keep empty)
            resolved_topic = current_topic
        else:
            resolved_topic = new_topic if new_topic else current_topic

        # ── pitched_topics: accumulate every unique source_pdf we actively pitch ──
        # Only track during PITCHING (not greeting, discovery, confirming, or CTA stages)
        # so the COMPLETED pivot knows exactly what the user has already heard.
        current_pitched: list[str] = list(state.get("pitched_topics", []))
        if stage == ConversationStage.PITCHING and resolved_topic and resolved_topic not in current_pitched:
            current_pitched = current_pitched + [resolved_topic]

        # ── discovery_turns_completed: increment after each DISCOVERY response ──
        # The stage_router reads this on the NEXT turn to gate DISCOVERY→PITCHING.
        # We only increment when we are actually in DISCOVERY and generated a response
        # (not a greeting turn, and not a CTA bypass which returns early above).
        discovery_turns_completed = state.get("discovery_turns_completed", 0)
        if stage == ConversationStage.DISCOVERY and not is_greeting_turn:
            discovery_turns_completed = discovery_turns_completed + 1

        logger.info(
            f"sales_node | stage={stage.value} | topic={resolved_topic} "
            f"| pitched={len(current_pitched)} | discovery_turns={discovery_turns_completed} | session={session}"
        )

        if span:
            span.update(output={
                "response_length": len(response),
                "sources": source_labels,
                "topic": resolved_topic,
                "pitched_count": len(current_pitched),
                "discovery_turns_completed": discovery_turns_completed,
            })

        return {
            "response": response,
            "sources": source_labels,
            "conversation_stage": stage.value,
            "conversation_history": updated_history,
            "cta_type": state.get("cta_type", ""),
            "current_topic": resolved_topic,
            "topic_switch_pending": False,
            "pending_user_input": "",
            "pending_chunks": [],
            "pitched_topics": current_pitched,
            "discovery_turns_completed": discovery_turns_completed,
        }

    return sales_node
