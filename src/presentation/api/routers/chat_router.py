from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from src.presentation.api.schemas.chat_schema import ChatRequest
from src.presentation.api.rate_limiter import limiter
from src.infrastructure.observability.app_logger import logger

router = APIRouter(tags=["Chat"])


@router.post("/chat")
@limiter.limit("20/minute")
async def chat(request: Request, body: ChatRequest):
    logger.info(f"POST /chat | session={body.session_id[:8]} | msg_len={len(body.message)}")

    async def event_stream():
        async for chunk in request.app.state.chat_use_case.stream(body.session_id, body.message):
            yield chunk

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
