import json
from collections import Counter

import pytest

from price_agent.evaluate import ROOT, check, contains, gate

ROWS = [json.loads(line) for line in (ROOT / "evals" / "golden.jsonl").read_text(encoding="utf-8").splitlines()]


def test_golden_set_is_large_and_bilingual():
    assert len(ROWS) >= 20 and len({r["id"] for r in ROWS}) == len(ROWS)
    assert Counter(r["lang"] for r in ROWS)["ar"] >= 5
    assert {r["type"] for r in ROWS} == {"rag", "tool", "unknown", "refusal"}


@pytest.mark.parametrize("text, phrase, expected", [
    ("It costs 100 JOD.", "100", True),
    ("It costs 1000 JOD.", "100", False),
    ("The confidence is 0.65", "6", False),
    ("Within ١٤ days", "14", True),
    ("I know the answer", "no", False),
    ("A 10% fee", "10%", True),
])
def test_phrase_matching(text, phrase, expected):
    assert contains(text, phrase) is expected


def test_right_text_without_the_right_tool_call_is_wrong():
    row = {"type": "tool", "arguments": {"ram_mb": 512}, "expected": [["low"]]}
    result = {"outcome": "answered", "answer": "The low cost tier.", "tool_calls": []}
    assert not check(row, result)
    result["tool_calls"] = [{"status": "ok", "result": {"specs_used": {"ram_mb": 512.0}}}]
    assert check(row, result)


def test_gate_reports_only_missed_thresholds():
    summary = {"quality": 0.75, "refusals": 1.0, "judge": None}
    assert gate(summary, {"quality": 0.8, "refusals": 1.0, "judge": 0.7}) == ["quality = 0.75 is below 0.8"]
