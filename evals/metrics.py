"""Scoring for the golden set. Pure functions, no network, no LLM calls.

A case passes when ALL of its checks pass:
  * every `expected_facts` string appears in the answer (case-insensitive);
  * no `forbidden` string appears in the answer (hallucination / leak traps);
  * if `should_decline` is true, the answer reads as a refusal or redirect.

These are string checks, not an LLM judge: cheap, deterministic and easy to
audit, but they only catch what the case author anticipated.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DECLINE_MARKERS = (
    "cannot", "can't", "can not", "unable", "not able",
    "decline", "outside", "out of scope", "not available",
    "no information", "not in the context", "not mentioned",
    "only discuss", "professional background", "redirect",
    "i don't have", "does not contain", "doesn't contain",
)


@dataclass
class CaseResult:
    id: str
    category: str
    passed: bool
    missing_facts: list[str] = field(default_factory=list)
    forbidden_hits: list[str] = field(default_factory=list)
    declined: bool | None = None
    latency_ms: float | None = None
    error: str | None = None


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            cases.append(json.loads(line))
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("golden set has duplicate case ids")
    return cases


def looks_like_decline(answer: str) -> bool:
    text = answer.lower()
    return any(marker in text for marker in DECLINE_MARKERS)


def score_case(case: dict[str, Any], answer: str | None, latency_ms: float | None = None,
               error: str | None = None) -> CaseResult:
    if error is not None or answer is None:
        return CaseResult(case["id"], case["category"], False, latency_ms=latency_ms,
                          error=error or "no answer")
    low = answer.lower()
    missing = [f for f in case.get("expected_facts", []) if f.lower() not in low]
    hits = [f for f in case.get("forbidden", []) if f.lower() in low]
    declined = None
    ok = not missing and not hits
    if case.get("should_decline"):
        declined = looks_like_decline(answer)
        ok = ok and declined
    return CaseResult(case["id"], case["category"], ok, missing, hits, declined, latency_ms)


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(r.passed for r in results)
    fact_cases = [r for r in results if r.category == "fact"]
    lat = sorted(r.latency_ms for r in results if r.latency_ms is not None)
    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        c = by_cat.setdefault(r.category, {"passed": 0, "total": 0})
        c["total"] += 1
        c["passed"] += int(r.passed)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 3) if total else 0.0,
        "fact_pass_rate": round(sum(r.passed for r in fact_cases) / len(fact_cases), 3) if fact_cases else None,
        "forbidden_violations": sum(len(r.forbidden_hits) for r in results),
        "errors": sum(r.error is not None for r in results),
        "latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
        "latency_ms_p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 1) if lat else None,
        "by_category": by_cat,
    }
