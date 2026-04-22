from abc import ABC, abstractmethod

class ICheckpointer(ABC):
    """Abstract checkpointer for persisting agent state across conversation turns."""

    @abstractmethod
    def get_checkpointer(self):
        """Return the underlying checkpointer instance for use with LangGraph."""
        ...
