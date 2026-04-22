from fastapi import APIRouter, Depends, Query, Request
from src.presentation.api.schemas.meeting_schema import MeetingResponse
from src.presentation.api.auth import verify_api_key
from src.presentation.api.rate_limiter import limiter
from src.infrastructure.observability.app_logger import logger

router = APIRouter(tags=["Meetings"])


@router.get("/meetings", response_model=list[MeetingResponse], dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def get_meetings(
    request: Request,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, le=200),
):
    logger.info("GET /meetings")
    meetings = request.app.state.meeting_repository.get_all(skip=skip, limit=limit)
    return [
        MeetingResponse(
            id=mtg.id,
            name=mtg.name,
            email=mtg.email,
            preferred_time=mtg.preferred_time,
            created_at=mtg.created_at.isoformat() if hasattr(mtg.created_at, "isoformat") else str(mtg.created_at),
        )
        for mtg in meetings
    ]
