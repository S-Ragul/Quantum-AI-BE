from __future__ import annotations

from abc import ABC, abstractmethod

from src.domain.entities.meeting_request import MeetingRequest


class IMeetingRepository(ABC):

    @abstractmethod
    def save(self, meeting: MeetingRequest) -> None: ...

    @abstractmethod
    def get_all(self, skip: int = 0, limit: int = 50) -> list[MeetingRequest]: ...
