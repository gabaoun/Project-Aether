import json
import logging
from datetime import UTC, datetime

from src.config.settings import settings

# Attributes every LogRecord carries; anything else came from `extra=...`.
_STANDARD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__
) | {"message", "asctime"}


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "funcName": record.funcName,
            "lineNo": record.lineno,
            "service": "project_aether",
        }
        
        # Structured fields passed via logger.info(..., extra={...}), e.g.
        # stage / duration_ms from src.utils.timing.stage_timer.
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and key not in log_obj:
                log_obj[key] = value

        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
            
        return json.dumps(log_obj, default=str)

def setup_logger() -> logging.Logger:
    """Configures and returns the root logger with JSON formatting."""
    logger = logging.getLogger("project_aether")
    
    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        
    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    
    return logger

# Initialize logger globally
logger = setup_logger()
