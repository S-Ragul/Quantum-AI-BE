from __future__ import annotations

from src.domain.entities.meeting_request import MeetingRequest
from src.domain.interfaces.repositories.i_meeting_repository import IMeetingRepository
from src.application.services.validation_service import ValidationService


class CollectMeetingUseCase:

    def __init__(
        self,
        validation_service: ValidationService,
        meeting_repo: IMeetingRepository,
    ) -> None:
        self._validation_service = validation_service
        self._meeting_repo = meeting_repo

    def execute(self, name: str, email: str, preferred_time: str, session_id: str) -> MeetingRequest:
        is_valid, error_message = self._validation_service.validate_name(name)
        if not is_valid:
            raise ValueError(f"Invalid name: {error_message}")

        is_valid, error_message = self._validation_service.validate_email(email)
        if not is_valid:
            raise ValueError(f"Invalid email: {error_message}")

        meeting = MeetingRequest(
            name=name.strip(),
            email=email.strip(),
            preferred_time=preferred_time.strip(),
            session_id=session_id,
        )
        self._meeting_repo.save(meeting)
        return meeting
