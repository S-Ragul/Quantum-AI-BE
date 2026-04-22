from __future__ import annotations

from abc import ABC, abstractmethod

from src.domain.entities.chunk import RetrievedChunk


class IRerankerService(ABC):

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]: ...
