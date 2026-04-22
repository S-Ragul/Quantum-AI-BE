from __future__ import annotations

import re
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from src.application.services.validation_service import ValidationService

# Minimum digit count accepted as a valid phone number (E.164 local minimum)
_MIN_PHONE_DIGITS = 10


def make_connect_agent_tool(collect_lead_use_case, validation_service: ValidationService):
    """Factory that returns the connect_agent LangChain tool.

    Dependencies are injected via closure so the @tool function signature stays
    LLM-friendly (only name + contact are visible to the model).
    session_id is sourced transparently from graph state via InjectedState.
    """

    @tool
    def connect_agent(name: str, contact: str, state: Annotated[dict, InjectedState]) -> str:
        """Collect user's name and contact info (email or phone) to connect them with a sales agent."""
        session_id = state.get("session_id", "")
        current_topic = state.get("current_topic", "")

        # ── Name validation ───────────────────────────────────────────────────
        name = name.strip()
        is_valid, error = validation_service.validate_name(name)
        if not is_valid:
            return error

        # ── Contact classification ────────────────────────────────────────────
        contact = contact.strip()
        digits_only = re.sub(r"\D", "", contact)
        is_email = "@" in contact
        is_phone = not is_email and len(digits_only) >= _MIN_PHONE_DIGITS

        if not is_email and not is_phone:
            return (
                "Please provide a valid email address or a phone number "
                f"(at least {_MIN_PHONE_DIGITS} digits) so we can reach you."
            )

        if is_email:
            is_valid, error = validation_service.validate_email(contact)
            if not is_valid:
                return error

        # ── Persist lead with correct field — no fake email hack ──────────────
        try:
            lead = collect_lead_use_case.execute(
                name=name,
                session_id=session_id,
                email=contact if is_email else "",
                phone=contact if is_phone else "",
            )
            return f"LEAD_SAVED: name={lead.name}, contact={contact}, topic={current_topic}"
        except ValueError as e:
            return f"There was an issue with your details: {e}. Please double-check and try again."
        except Exception:
            return "Sorry, there was an unexpected error saving your details. Please try again."

    return connect_agent
