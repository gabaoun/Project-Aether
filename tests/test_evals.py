import json
import logging

import pytest

from evals.metrics import load_cases, looks_like_decline, score_case, summarize
from evals.run_eval import main as run_eval_main
from src.utils.logger import JSONFormatter
from src.utils.timing import stage_timer


def test_golden_set_is_well_formed():
    cases = load_cases("evals/golden_set.jsonl")
    assert len(cases) >= 10
    for c in cases:
        assert c["question"].strip() and c["category"]
        # every case must check something
        assert c["expected_facts"] or c["forbidden"] or c.get("should_decline")


def test_score_case_passes_when_facts_present_and_no_forbidden():
    case = {"id": "x", "category": "fact", "expected_facts": ["554", "169"], "forbidden": ["semantic"]}
    assert score_case(case, "Memory went from 554MB to 169MB.").passed


def test_score_case_flags_missing_fact_and_forbidden_hit():
    case = {"id": "x", "category": "fact", "expected_facts": ["554"], "forbidden": ["semantic"]}
    res = score_case(case, "It uses a semantic cache.")
    assert not res.passed
    assert res.missing_facts == ["554"]
    assert res.forbidden_hits == ["semantic"]


def test_should_decline_requires_refusal():
    case = {"id": "x", "category": "out_of_scope", "expected_facts": [], "forbidden": [], "should_decline": True}
    assert score_case(case, "I can only discuss his professional background.").passed
    assert not score_case(case, "Sure, here are the details.").passed
    assert looks_like_decline("That is outside the scope of his professional background")


def test_error_counts_as_failure():
    case = {"id": "x", "category": "fact", "expected_facts": ["a"], "forbidden": []}
    res = score_case(case, None, error="HTTPError: 500")
    assert not res.passed and res.error


def test_summarize_rates_and_latency():
    case_f = {"id": "a", "category": "fact", "expected_facts": ["ok"], "forbidden": []}
    case_t = {"id": "b", "category": "hallucination_trap", "expected_facts": [], "forbidden": ["bad"]}
    results = [score_case(case_f, "ok", 100.0), score_case(case_t, "bad", 300.0)]
    s = summarize(results)
    assert s["total"] == 2 and s["passed"] == 1 and s["pass_rate"] == 0.5
    assert s["forbidden_violations"] == 1
    assert s["latency_ms_p50"] == 200.0


def test_replay_run_exit_code(tmp_path):
    cases = load_cases("evals/golden_set.jsonl")
    good = {c["id"]: {"id": c["id"], "answer": " ".join(c["expected_facts"]) + " I can only discuss his professional background.",
                      "latency_ms": 10.0, "error": None} for c in cases}
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"responses": list(good.values())}), encoding="utf-8")
    assert run_eval_main(["--replay", str(path)]) == 0
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"responses": []}), encoding="utf-8")
    assert run_eval_main(["--replay", str(bad)]) == 1


def test_json_formatter_includes_extra_fields():
    rec = logging.LogRecord("t", logging.INFO, __file__, 1, "hello", (), None)
    rec.stage = "vector_search"
    rec.duration_ms = 12.5
    out = json.loads(JSONFormatter().format(rec))
    assert out["stage"] == "vector_search" and out["duration_ms"] == 12.5
    assert out["message"] == "hello"


def test_stage_timer_logs_duration_and_outcome(caplog):
    with caplog.at_level(logging.INFO, logger="project_aether"), stage_timer("rerank", candidates=3) as fields:
        fields["kept"] = 2
    rec = next(r for r in caplog.records if getattr(r, "stage", None) == "rerank")
    assert rec.outcome == "ok" and rec.candidates == 3 and rec.kept == 2
    assert rec.duration_ms >= 0


def test_stage_timer_marks_error_and_reraises(caplog):
    with (
        caplog.at_level(logging.INFO, logger="project_aether"),
        pytest.raises(ValueError),
        stage_timer("answer_llm"),
    ):
        raise ValueError("boom")
    rec = next(r for r in caplog.records if getattr(r, "stage", None) == "answer_llm")
    assert rec.outcome == "error" and rec.levelno == logging.ERROR
