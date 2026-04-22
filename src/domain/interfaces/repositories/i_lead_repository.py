from __future__ import annotations

from abc import ABC, abstractmethod

from src.domain.entities.lead import Lead


class ILeadRepository(ABC):

    @abstractmethod
    def save_lead(self, lead: Lead) -> None: ...

    @abstractmethod
    def get_all_leads(self, skip: int = 0, limit: int = 50) -> list[Lead]: ...

    @abstractmethod
    def delete_lead(self, lead_id: str) -> None: ...
