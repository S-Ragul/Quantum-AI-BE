from fastapi import APIRouter, Depends, Query, Request
from src.presentation.api.schemas.lead_schema import LeadResponse
from src.presentation.api.auth import verify_api_key
from src.presentation.api.rate_limiter import limiter
from src.infrastructure.observability.app_logger import logger

router = APIRouter(tags=["Leads"])


@router.get("/leads", response_model=list[LeadResponse], dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def get_leads(
    request: Request,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, le=200),
):
    logger.info("GET /leads")
    leads = request.app.state.lead_repository.get_all_leads(skip=skip, limit=limit)
    return [
        LeadResponse(
            id=l.id,
            name=l.name,
            email=l.email,
            phone=l.phone,
            created_at=str(l.created_at),
        )
        for l in leads
    ]


@router.delete("/leads/{lead_id}", status_code=204, dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def delete_lead(lead_id: str, request: Request):
    logger.info(f"DELETE /leads/{lead_id}")
    request.app.state.lead_repository.delete_lead(lead_id)
    return None
