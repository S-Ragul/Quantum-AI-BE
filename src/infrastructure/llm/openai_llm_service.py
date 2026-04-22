from __future__ import annotations

from openai import OpenAI

from config.settings import settings
from src.domain.interfaces.services.i_llm_service import ILLMService
from src.infrastructure.observability.app_logger import logger
from src.infrastructure.observability.langfuse_tracer import tracer


class OpenAILLMService(ILLMService):

    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY, timeout=30.0)
        self.model = settings.OPENAI_MODEL

    def complete(
        self,
        system_prompt: str,
        user_message: str,
        metadata: dict | None = None,
    ) -> str:
        # "node" metadata lets callers label which graph node triggered this call
        node = (metadata or {}).get("node", "llm")

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=settings.LLM_TEMPERATURE,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )

        logger.debug(f"LLM call | tokens: {response.usage.total_tokens}")

        result = response.choices[0].message.content
        if result is None:
            raise RuntimeError("LLM returned empty content")

        # Attach a generation observation to the current request trace.
        # generation() automatically uses the ContextVar trace set by
        # ChatUseCase.stream() — no explicit trace reference needed.
        tracer.generation(
            name=f"llm.{node}",
            model=self.model,
            input_data={"system": system_prompt, "user": user_message},
            output_data={"response": result},
            usage={
                "input": response.usage.prompt_tokens,
                "output": response.usage.completion_tokens,
                "total": response.usage.total_tokens,
            },
        )

        return result
