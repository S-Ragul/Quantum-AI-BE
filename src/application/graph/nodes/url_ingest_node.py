from __future__ import annotations

from src.application.graph.state import AgentState
from src.domain.utils.url_safety import validate_url_safe
from src.infrastructure.observability.app_logger import logger


def create_url_ingest_node(ingest_url_use_case, conversation_service):
    """
    Factory that returns the url_ingest_node.
    Called when input_guard detects a URL in the user message.
    Scrapes the URL, stores content in Qdrant, and returns a confirmation response.
    """

    def url_ingest_node(state: AgentState) -> dict:
        url = state.get("ingested_url", "")
        session_id = state.get("session_id", "")

        if not url:
            logger.warning(f"url_ingest_node | no URL in state | session={session_id[:8]}")
            return {"response": "I couldn't find a valid URL to process. Please share a full URL starting with http:// or https://.", "is_url_ingestion": False}

        # ── SSRF guard ───────────────────────────────────────────────────────
        try:
            validate_url_safe(url)
        except ValueError as ssrf_err:
            logger.warning(f"url_ingest_node | SSRF blocked: {ssrf_err} | url={url} | session={session_id[:8]}")
            return {
                "response": "That URL isn't accessible — internal or private addresses cannot be ingested. Please share a public URL.",
                "is_url_ingestion": False,
            }

        logger.info(f"url_ingest_node | ingesting url={url} | session={session_id[:8]}")

        try:
            result = ingest_url_use_case.execute(url)
            chunks = result.get("chunks_indexed", 0)
            domain = result.get("domain", url)
            response = (
                f"I've successfully loaded the content from **{domain}** ({chunks} knowledge chunks indexed). "
                f"You can now ask me anything about it!"
            )
            logger.info(f"url_ingest_node | success | chunks={chunks} | domain={domain} | session={session_id[:8]}")

        except Exception as e:
            err = str(e).lower()
            if "duplicate" in err or "already" in err:
                response = (
                    f"I already have the content from that URL in my knowledge base. "
                    f"Go ahead and ask me anything about it!"
                )
                logger.info(f"url_ingest_node | duplicate URL | session={session_id[:8]}")
            elif "no content" in err or "scrape" in err:
                response = (
                    f"I wasn't able to load content from that URL. "
                    f"The page may be behind a login or block automated access. "
                    f"Please try a different URL."
                )
                logger.warning(f"url_ingest_node | scrape failed: {e} | session={session_id[:8]}")
            else:
                response = (
                    f"I encountered an issue loading that URL. Please check the link and try again."
                )
                logger.error(f"url_ingest_node | error: {e} | session={session_id[:8]}")

        # Update conversation history using injected conversation_service
        history = state.get("conversation_history", [])
        updated_history = conversation_service.append_message(history, "user", state.get("user_input", url))
        updated_history = conversation_service.append_message(updated_history, "assistant", response)

        return {
            "response": response,
            "conversation_history": updated_history,
            "is_url_ingestion": False,  # reset for next turn
        }

    return url_ingest_node
