from __future__ import annotations

from abc import ABC, abstractmethod


class IFileStorageService(ABC):

    @abstractmethod
    def upload(self, file_bytes: bytes, filename: str) -> str: ...

    @abstractmethod
    def download(self, key: str) -> bytes: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def list_files(self) -> list[str]: ...

    @abstractmethod
    def get_presigned_url(self, key: str, expires: int = 3600) -> str: ...
