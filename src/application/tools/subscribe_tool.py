from __future__ import annotations

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from src.application.services.validation_service import ValidationService


def make_subscribe_tool(collect_subscription_use_case, validation_service: ValidationService):
    """
    Factory that injects collect_subscription_use_case and validation_service via closure.
    Returns a LangChain @tool for the SUBSCRIPTION CTA.
    session_id is sourced from graph state via InjectedState — invisible to the LLM.
    """

    @tool
    def subscribe(email: str, state: Annotated[dict, InjectedState]) -> str:
        """Subscribe the user to newsletters and product updates."""
        session_id = state.get("session_id", "")
        current_topic = state.get("current_topic", "")

        email = email.strip()
        is_valid, error = validation_service.validate_email(email)
        if not is_valid:
            return error

        try:
            subscription = collect_subscription_use_case.execute(
                email=email,
                session_id=session_id,
            )
            return (
                f"SUBSCRIPTION_SAVED: email={subscription.email}, topic={current_topic}"
            )
        except ValueError as e:
            return f"There was an issue with your email: {e}. Please provide a valid email address."
        except Exception:
            return "Sorry, there was an unexpected error processing your subscription. Please try again."

    return subscribe
