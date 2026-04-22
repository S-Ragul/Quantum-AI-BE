from typing import TypedDict

from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    session_id: str
    user_input: str
    trigger_type: str                  # "greeting_init" | "user_message" — single source of truth
    conversation_history: list[dict]   # list of {role, content}
    conversation_stage: str            # ConversationStage enum value (stored as string)
    retrieved_chunks: list[dict]       # list of chunk dicts {text, source_pdf, page_number, relevance_score, parent_chunk_id}
    is_safe: bool
    guardrail_reason: str
    guardrail_category: str
    lead_name: str
    lead_email: str
    validation_errors: list[str]
    response: str
    sources: list[str]                 # Friendly source names used to generate the response (default [])
    cta_type: str                      # CtaType enum value — set when user selects a CTA (default "")
    cta_messages: list[BaseMessage]    # Accumulated messages for the CTA LLM loop (plain list, replaced on each write)
    meeting_time: str                  # Preferred meeting time collected during BOOKING_MEETING stage (default "")
    selected_brochure: str             # Brochure name collected during REQUESTING_BROCHURE stage (default "")
    search_query: str                  # Optionally rewritten search query used for retrieval (default "")
    is_url_ingestion: bool             # True when user message is a URL to ingest
    ingested_url: str                  # The URL extracted from the user message
    current_topic: str                 # source_pdf of the topic currently being discussed (default "")
    topic_switch_pending: bool         # True when bot has asked user to confirm a topic switch
    pending_user_input: str            # The deferred user query awaiting topic switch confirmation
    pending_chunks: list[dict]         # Retrieved chunks for the pending (deferred) query
    user_intent: str                   # "direct" = explicit product question, "exploratory" = vague/conversational
    # ── Phase 3: topic lifecycle tracking ────────────────────────────────────
    pitched_topics: list[str]          # source_pdf values already pitched this session — prevents post-CTA repetition
    # ── Phase 4: discovery lifecycle tracking ─────────────────────────────────
    discovery_turns_completed: int     # how many DISCOVERY turns have run — gates DISCOVERY→PITCHING transition
    # ── Buyer intent stage (TOFU / MOFU / BOFU) ────────────────────────────────
    buyer_stage: str                   # "TOFU" | "MOFU" | "BOFU" — set by buyer_stage_classifier_node
    # ── CTA loop guard ─────────────────────────────────────────────────────────
    cta_tool_calls: int                # incremented by cta_tool_node; caps CTA tool loop at _MAX_CTA_TOOL_CALLS
