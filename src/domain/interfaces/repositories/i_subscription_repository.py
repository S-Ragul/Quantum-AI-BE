from __future__ import annotations

from abc import ABC, abstractmethod

from src.domain.entities.subscription import Subscription


class ISubscriptionRepository(ABC):

    @abstractmethod
    def save(self, subscription: Subscription) -> None: ...

    @abstractmethod
    def get_all(self, skip: int = 0, limit: int = 50) -> list[Subscription]: ...
