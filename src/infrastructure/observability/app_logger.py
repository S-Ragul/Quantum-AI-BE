import sys
from loguru import logger

from config.settings import settings

# Remove the default loguru handler
logger.remove()

_LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{line} | {message}"

# Console handler: colorized output to stderr
logger.add(
    sys.stderr,
    format=_LOG_FORMAT,
    colorize=True,
    level=settings.LOG_LEVEL,
)

# Rotating file handler
try:
    logger.add(
        settings.LOG_FILE_PATH,
        format=_LOG_FORMAT,
        level=settings.LOG_LEVEL,
        rotation=settings.LOG_ROTATION,
        retention=settings.LOG_RETENTION,
    )
except Exception as exc:  # noqa: BLE001
    logger.warning(f"Could not initialise file log handler: {exc}. Logging to console only.")

__all__ = ["logger"]
