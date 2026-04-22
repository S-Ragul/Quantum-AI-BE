from abc import ABC, abstractmethod

class ICompiledGraph(ABC):
    """Abstract interface for a compiled agent graph."""

    @abstractmethod
    def invoke(self, input: dict, config: dict) -> dict:
        """Run the graph for one turn and return the final state."""
        ...
