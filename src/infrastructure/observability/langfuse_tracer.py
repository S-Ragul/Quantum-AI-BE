from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional

from config.settings import settings
from src.infrastructure.observability.app_logger import logger

# Holds the active Langfuse trace for the current async context.
# Set once per chat request in ChatUseCase.stream(); all nodes read it.
_current_trace: ContextVar = ContextVar("langfuse_trace", default=None)


class LangFuseTracer:
    """Thin wrapper around the Langfuse SDK that degrades gracefully when
    credentials are absent.

    Architecture:
    - chat_use_case.stream() opens one trace per request via trace()
    - The trace is stored in _current_trace (ContextVar) so all graph nodes
      and infrastructure services can attach spans without explicit passing
    - generation() logs LLM calls; span() logs any other operation
    - Everything is a no-op when credentials are absent
    """

    def __init__(self) -> None:
        if getattr(settings, "LANGFUSE_PUBLIC_KEY", None):
            try:
                from langfuse import Langfuse

                self.client: Optional[object] = Langfuse(
                    public_key=settings.LANGFUSE_PUBLIC_KEY,
                    secret_key=settings.LANGFUSE_SECRET_KEY,
                    host=settings.LANGFUSE_HOST,
                )
                logger.info("LangFuse tracer initialized")
            except Exception as exc:
                logger.error(f"Failed to initialize LangFuse tracer: {exc}")
                self.client = None
        else:
            self.client = None
            logger.warning("LangFuse tracer disabled — no credentials")

    @contextmanager
    def trace(self, name: str, session_id: str):
        """Context manager that creates one root Langfuse trace per request.

        Sets _current_trace so all nested spans/generations can attach
        without needing an explicit trace reference.
        Yields ``None`` silently when the client is not configured.
        """
        if self.client is None:
            yield None
            return

        _trace = self.client.trace(name=name, session_id=session_id)
        token = _current_trace.set(_trace)
        try:
            yield _trace
        finally:
            _current_trace.reset(token)
            self.client.flush()

    def get_current_trace(self):
        """Return the active trace for the current async context, or None."""
        return _current_trace.get()

    def span(self, trace, name: str, input_data: dict, output_data: dict = None):
        """Create a span observation on *trace*.

        When *trace* is None, falls back to the contextvar trace automatically.
        This means infrastructure services (embeddings, reranker) that pass
        None will correctly attach to the active request trace.
        """
        resolved = trace if trace is not None else _current_trace.get()
        if resolved is None:
            return None

        try:
            return resolved.span(name=name, input=input_data, output=output_data)
        except Exception as exc:
            logger.error(f"LangFuse span error in '{name}': {exc}")
            return None

    def generation(
        self,
        name: str,
        model: str,
        input_data: dict,
        output_data: dict = None,
        usage: dict = None,
    ):
        """Create a generation (LLM call) observation on the current trace.

        Automatically uses the contextvar trace — no trace argument needed.
        Shows up as a dedicated 'generation' type in Langfuse with full
        token cost tracking when usage is provided.
        """
        _trace = _current_trace.get()
        if _trace is None:
            return None

        try:
            return _trace.generation(
                name=name,
                model=model,
                input=input_data,
                output=output_data,
                usage=usage,
            )
        except Exception as exc:
            logger.error(f"LangFuse generation error in '{name}': {exc}")
            return None


# Module-level singleton
tracer = LangFuseTracer()

__all__ = ["LangFuseTracer", "tracer"]
