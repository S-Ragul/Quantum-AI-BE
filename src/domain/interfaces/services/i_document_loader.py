from __future__ import annotations

from abc import ABC, abstractmethod

from src.domain.entities.chunk import RetrievedChunk


class IDocumentLoader(ABC):

    @abstractmethod
    def load(self, file_bytes: bytes, filename: str) -> list[RetrievedChunk]: ...
