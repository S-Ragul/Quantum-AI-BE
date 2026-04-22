from langgraph.checkpoint.redis import RedisSaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from config.settings import settings
from src.infrastructure.observability.app_logger import logger


async def create_async_checkpointer() -> AsyncRedisSaver:
    """Create and set up an AsyncRedisSaver for use with async graph execution.
    Must be called from within a running async event loop (e.g. FastAPI lifespan).
    """
    saver = AsyncRedisSaver(redis_url=settings.REDIS_URL)
    await saver.asetup()
    logger.info(f"AsyncRedisSaver initialized: {settings.REDIS_URL}")
    return saver


def create_sync_checkpointer() -> RedisSaver:
    """Create and set up a RedisSaver for use with sync graph execution (e.g. scripts)."""
    saver = RedisSaver(redis_url=settings.REDIS_URL)
    saver.setup()
    logger.info(f"RedisSaver (sync) initialized: {settings.REDIS_URL}")
    return saver
