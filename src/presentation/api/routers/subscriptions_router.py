from fastapi import APIRouter, Depends, Query, Request
from src.presentation.api.schemas.subscription_schema import SubscriptionResponse
from src.presentation.api.auth import verify_api_key
from src.presentation.api.rate_limiter import limiter
from src.infrastructure.observability.app_logger import logger

router = APIRouter(tags=["Subscriptions"])


@router.get("/subscriptions", response_model=list[SubscriptionResponse], dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def get_subscriptions(
    request: Request,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, le=200),
):
    logger.info("GET /subscriptions")
    subscriptions = request.app.state.subscription_repository.get_all(skip=skip, limit=limit)
    return [
        SubscriptionResponse(
            id=sub.id,
            email=sub.email,
            created_at=sub.created_at.isoformat() if hasattr(sub.created_at, "isoformat") else str(sub.created_at),
        )
        for sub in subscriptions
    ]
