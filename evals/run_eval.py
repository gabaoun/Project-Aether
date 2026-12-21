"""Run the golden set against a live Aether API, or re-score saved responses.

Live:    python -m evals.run_eval --base-url http://localhost:8000 --out evals/last_run.json
Replay:  python -m evals.run_eval --replay evals/last_run.json     (no network)

The live run needs a deployed index with the portfolio documents ingested, plus
Groq and Chroma credentials on the server side. Cache hits are reported but not
excluded: add a unique suffix to questions if you want to bypass the cache.
Exit code 1 when pass_rate < --min-pass-rate, so it can gate a change.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

from evals.metrics import CaseResult, load_cases, score_case, summarize

DEFAULT_SET = Path(__file__).with_name("golden_set.jsonl")


def run_live(cases, base_url: str, timeout: float) -> tuple[list[CaseResult], list[dict]]:
    results, raw = [], []
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        for case in cases:
            start = time.perf_counter()
            answer = error = None
            try:
                resp = client.post("/query", json={"query": case["question"]})
                resp.raise_for_status()
                answer = resp.json()["answer"]
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            latency = (time.perf_counter() - start) * 1000
            raw.append({"id": case["id"], "answer": answer, "latency_ms": round(latency, 1), "error": error})
            results.append(score_case(case, answer, latency, error))
            time.sleep(3.1)  # stay under the API's 20 requests/minute limit
    return results, raw


def run_replay(cases, replay_path: str) -> tuple[list[CaseResult], list[dict]]:
    saved = {r["id"]: r for r in json.loads(Path(replay_path).read_text(encoding="utf-8"))["responses"]}
    results = []
    for case in cases:
        r = saved.get(case["id"])
        if r is None:
            results.append(score_case(case, None, error="missing from replay file"))
        else:
            results.append(score_case(case, r["answer"], r.get("latency_ms"), r.get("error")))
    return results, list(saved.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(DEFAULT_SET))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--base-url")
    src.add_argument("--replay")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--out")
    ap.add_argument("--min-pass-rate", type=float, default=0.8)
    args = ap.parse_args(argv)

    cases = load_cases(args.cases)
    results, raw = run_live(cases, args.base_url, args.timeout) if args.base_url else run_replay(cases, args.replay)
    summary = summarize(results)

    for r in results:
        flag = "PASS" if r.passed else "FAIL"
        detail = r.error or "; ".join(filter(None, [
            f"missing={r.missing_facts}" if r.missing_facts else "",
            f"forbidden={r.forbidden_hits}" if r.forbidden_hits else "",
            "no-decline" if r.declined is False else "",
        ]))
        print(f"{flag}  {r.id:<18} {r.category:<20} {detail}")
    print(json.dumps(summary, indent=2))

    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "responses": raw}, indent=2), encoding="utf-8")
    return 0 if summary["pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())
