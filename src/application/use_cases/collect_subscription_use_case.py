from __future__ import annotations

from datetime import datetime

from src.domain.entities.subscription import Subscription
from src.domain.interfaces.repositories.i_subscription_repository import ISubscriptionRepository
from src.application.services.validation_service import ValidationService


class CollectSubscriptionUseCase:

    def __init__(
        self,
        validation_service: ValidationService,
        subscription_repo: ISubscriptionRepository,
    ) -> None:
        self._validation_service = validation_service
        self._subscription_repo = subscription_repo

    def execute(self, email: str, session_id: str) -> Subscription:
        is_valid, error_message = self._validation_service.validate_email(email)
        if not is_valid:
            raise ValueError(f"Invalid email: {error_message}")

        subscription = Subscription(
            email=email.strip(),
            session_id=session_id,
        )
        self._subscription_repo.save(subscription)
        return subscription
