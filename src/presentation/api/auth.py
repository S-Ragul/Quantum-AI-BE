import secrets

from fastapi import Depends, HTTPException
from fastapi.security import APIKeyHeader
from config.settings import settings

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=True)


async def verify_api_key(api_key: str = Depends(API_KEY_HEADER)) -> None:
    if not secrets.compare_digest(api_key, settings.ADMIN_API_KEY):
        raise HTTPException(status_code=403, detail="Forbidden")
