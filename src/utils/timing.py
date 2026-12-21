"""Per-stage latency logging.

`stage_timer` wraps one step of the request path (LLM call, vector search,
rerank...) and emits a single structured log line with its duration, so a slow
request can be traced to the stage that caused it. It works around both sync
and `await` blocks. Never pass user text (query, answer) as a field: queries can
contain personal data and are deliberately kept out of the logs.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from src.utils.logger import logger


@contextmanager
def stage_timer(stage: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Log `stage` with `duration_ms` and `outcome` ("ok" or "error").

    The yielded dict lets the caller attach extra fields discovered inside the
    block (e.g. result counts) before the line is emitted.
    """
    extra: dict[str, Any] = dict(fields)
    start = time.perf_counter()
    try:
        yield extra
    except Exception:
        extra["outcome"] = "error"
        raise
    else:
        extra.setdefault("outcome", "ok")
    finally:
        extra["stage"] = stage
        extra["duration_ms"] = round((time.perf_counter() - start) * 1000, 1)
        level = "error" if extra.get("outcome") == "error" else "info"
        getattr(logger, level)(f"stage {stage} finished", extra=extra)
