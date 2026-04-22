from __future__ import annotations

from enum import Enum


class CtaType(Enum):
    CONVERSATION = "conversation"
    SUBSCRIPTION = "subscription"
    MEETING = "meeting"
    BROCHURE = "brochure"
