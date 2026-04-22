from __future__ import annotations

from src.domain.interfaces.repositories.i_lead_repository import ILeadRepository
from src.domain.entities.lead import Lead
from src.application.services.validation_service import ValidationService
from src.infrastructure.observability.app_logger import logger


class CollectLeadUseCase:

    def __init__(
        self,
        lead_repository: ILeadRepository,
        validation_service: ValidationService,
    ) -> None:
        self._lead_repository = lead_repository
        self._validation_service = validation_service

    def execute(
        self,
        name: str,
        session_id: str,
        email: str = "",
        phone: str = "",
    ) -> Lead:
        """Persist a sales lead.

        Either *email* or *phone* must be supplied — both may be provided.
        Raises ValueError for any validation failure so callers can surface
        a natural-language error without catching generic exceptions.
        """
        name = name.strip()
        is_valid, error_message = self._validation_service.validate_name(name)
        if not is_valid:
            raise ValueError(f"Invalid name: {error_message}")

        email = email.strip()
        phone = phone.strip()

        if not email and not phone:
            raise ValueError("At least one contact method (email or phone) is required.")

        if email:
            is_valid, error_message = self._validation_service.validate_email(email)
            if not is_valid:
                raise ValueError(f"Invalid email: {error_message}")

        lead = Lead(
            name=name,
            email=email,
            phone=phone,
            session_id=session_id,
        )
        self._lead_repository.save_lead(lead)
        contact_display = email or phone
        logger.info(f"Lead collected: {lead.name} ({contact_display}) | session={session_id[:8]}")
        return lead
