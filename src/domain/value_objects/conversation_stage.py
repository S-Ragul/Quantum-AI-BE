from __future__ import annotations

from enum import Enum


class ConversationStage(Enum):
    GREETING = "GREETING"
    DISCOVERY = "DISCOVERY"
    PITCHING = "PITCHING"
    CONFIRMING = "CONFIRMING"
    OFFERING_CTA = "OFFERING_CTA"
    CONNECTING_AGENT = "CONNECTING_AGENT"
    SUBSCRIBING = "SUBSCRIBING"
    BOOKING_MEETING = "BOOKING_MEETING"
    REQUESTING_BROCHURE = "REQUESTING_BROCHURE"
    COMPLETED = "COMPLETED"


CTA_ACTIVE_STAGES: frozenset[ConversationStage] = frozenset({
    ConversationStage.OFFERING_CTA,
    ConversationStage.CONNECTING_AGENT,
    ConversationStage.SUBSCRIBING,
    ConversationStage.BOOKING_MEETING,
    ConversationStage.REQUESTING_BROCHURE,
})
