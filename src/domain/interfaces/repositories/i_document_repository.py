from __future__ import annotations

from abc import ABC, abstractmethod

from src.domain.entities.document import Document


class IDocumentRepository(ABC):

    @abstractmethod
    def save(self, doc: Document) -> None: ...

    @abstractmethod
    def get_by_hash(self, file_hash: str) -> Document | None: ...

    @abstractmethod
    def get_by_filename(self, filename: str) -> Document | None: ...

    @abstractmethod
    def get_all(self) -> list[Document]: ...

    @abstractmethod
    def delete(self, doc_id: str) -> None: ...
