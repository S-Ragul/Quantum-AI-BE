from __future__ import annotations

from abc import ABC, abstractmethod

from src.domain.entities.chunk import RetrievedChunk


class IVectorStoreService(ABC):

    @abstractmethod
    def upsert(self, chunks: list[RetrievedChunk], file_hash: str, vectors: list[list[float]]) -> None: ...

    @abstractmethod
    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]: ...

    @abstractmethod
    def delete_by_file_hash(self, file_hash: str) -> None: ...

    @abstractmethod
    def sample_by_source(self, query_vector: list[float], top_sources: int) -> list[RetrievedChunk]: ...

    def search_with_filter(
        self, query_vector: list[float], top_k: int, filters: dict
    ) -> list[RetrievedChunk]:
        """Semantic search with metadata pre-filtering. Default falls back to unfiltered search."""
        return self.search(query_vector, top_k)

    def search_keyword(self, keywords: list[str], top_k: int) -> list[RetrievedChunk]:
        """Full-text keyword search for exact term matching. Default returns empty list."""
        return []
