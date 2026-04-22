class ConversationService:
    """Manages conversation history. Stage transitions live in graph nodes."""

    def append_message(self, history: list[dict], role: str, content: str) -> list[dict]:
        return history + [{"role": role, "content": content}]

    def format_history_for_llm(self, history: list[dict]) -> list[dict]:
        return history[-10:]
