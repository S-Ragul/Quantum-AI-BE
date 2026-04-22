from __future__ import annotations

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from src.application.services.validation_service import ValidationService
from src.infrastructure.observability.app_logger import logger


def _normalize_time(raw: str) -> str:
    """
    Convert natural language time expressions to a human-readable datetime string.
    Uses parsedatetime (handles relative expressions like 'next Monday 3pm')
    with dateparser as fallback. Returns the raw string if both fail.

    Examples:
      'tomorrow at 7 PM'       → '2026-03-10 19:00'
      'next Monday 3pm'        → '2026-03-16 15:00'
      'March 15 at 2pm'        → '2026-03-15 14:00'
      'next week Friday morning'→ '2026-03-13 06:00'
    """
    import datetime

    # Primary: parsedatetime — best for relative expressions
    try:
        import parsedatetime
        cal = parsedatetime.Calendar()
        struct, status = cal.parse(raw.strip())
        if status:
            return datetime.datetime(*struct[:6]).strftime("%Y-%m-%d %H:%M")
    except Exception as e:
        logger.warning(f"book_meeting_tool | parsedatetime error: {e}")

    # Fallback: dateparser
    try:
        import dateparser
        parsed = dateparser.parse(raw, settings={"PREFER_DATES_FROM": "future", "RETURN_AS_TIMEZONE_AWARE": False})
        if parsed:
            return parsed.strftime("%Y-%m-%d %H:%M")
    except Exception as e:
        logger.warning(f"book_meeting_tool | dateparser error: {e}")

    return raw.strip()


def make_book_meeting_tool(collect_meeting_use_case, validation_service: ValidationService):
    """
    Factory that injects collect_meeting_use_case and validation_service via closure.
    Returns a LangChain @tool for the MEETING CTA.
    session_id is sourced from graph state via InjectedState — invisible to the LLM.
    """

    @tool
    def book_meeting(name: str, email: str, preferred_time: str, state: Annotated[dict, InjectedState]) -> str:
        """Book a meeting for the user with a sales representative."""
        session_id = state.get("session_id", "")
        current_topic = state.get("current_topic", "")

        name = name.strip()
        is_valid, error = validation_service.validate_name(name)
        if not is_valid:
            return f"The name provided is not valid: {error} Please ask the user to provide their correct full name."

        email = email.strip()
        is_valid, error = validation_service.validate_email(email)
        if not is_valid:
            return f"The email provided is not valid: {error} Please ask the user to provide a correct email address."

        normalized_time = _normalize_time(preferred_time)

        try:
            meeting = collect_meeting_use_case.execute(
                name=name,
                email=email,
                preferred_time=normalized_time,
                session_id=session_id,
            )
            return (
                f"MEETING_BOOKED: name={meeting.name}, email={meeting.email}, "
                f"time={meeting.preferred_time}, topic={current_topic}"
            )
        except ValueError as e:
            return f"There was a problem with your details: {e}. Please correct and try again."
        except Exception:
            return "Sorry, there was an unexpected error booking your meeting. Please try again."

    return book_meeting
