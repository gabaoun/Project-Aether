"""
Exact-match cache for answers, kept in the process memory.

One web instance serves the demo, so no external store is needed. Entries are
keyed by the question text and a version of the documents, models and prompts,
expire after an hour and are dropped oldest first when the cache is full.
"""

import time


class ResponseCache:
    def __init__(self, ttl_seconds: float = 3600.0, max_entries: int = 500) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: dict[tuple[str, str], tuple[float, str]] = {}

    def get_cache(self, query: str, version: str) -> str | None:
        entry = self._entries.get((version, query))
        if entry is None:
            return None
        expires_at, answer = entry
        if time.monotonic() >= expires_at:
            del self._entries[(version, query)]
            return None
        return answer

    def set_cache(self, query: str, answer: str, version: str) -> None:
        self._entries.pop((version, query), None)
        if len(self._entries) >= self.max_entries:
            del self._entries[next(iter(self._entries))]
        self._entries[(version, query)] = (time.monotonic() + self.ttl_seconds, answer)
