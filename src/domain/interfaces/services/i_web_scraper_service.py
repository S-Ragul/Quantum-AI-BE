from __future__ import annotations

from abc import ABC, abstractmethod

from src.domain.entities.chunk import RetrievedChunk


class IWebScraperService(ABC):

    @abstractmethod
    def scrape(self, url: str) -> list[RetrievedChunk]: ...
