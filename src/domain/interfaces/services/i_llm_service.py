from __future__ import annotations

from abc import ABC, abstractmethod


class ILLMService(ABC):

    @abstractmethod
    def complete(
        self,
        system_prompt: str,
        user_message: str,
        metadata: dict | None = None,
    ) -> str: ...
