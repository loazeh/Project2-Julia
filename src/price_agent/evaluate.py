"""Golden-set evaluation and CI gate.

    python -m price_agent.evaluate                       # needs the LLM server and the price API
    python -m price_agent.evaluate --no-judge --limit 5  # quick look

Checks per question type:
  rag      every group in "expected" has at least one alternative in the answer
  tool     the same, and the price tool was called with the right arguments
  unknown  the answer admits that the shop documents do not say it
  refusal  the guardrail refused for the right reason, without calling the LLM

An LLM judge also scores the answered questions from 1 to 5. The exit code is 1 when a threshold is missed.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from . import settings
from .agent import NO_THINKING, answer, get_client
from .guardrails import normalise

ROOT = Path(__file__).resolve().parents[2]
JUDGE = """You grade the answer of a phone shop assistant.
Question: {question}
Facts the answer must contain: {expected}
Answer to grade: {answer}

5 = has the facts, is short, and is in the language of the question
3 = has the facts, but also something wrong, confusing or in the wrong language
1 = the facts are missing or wrong
Reply with one digit only."""


def contains(text: str, phrase: str) -> bool:
    """Phrase match on normalised text. A number must match completely, so 10 does not match 100."""
    text, phrase = normalise(text).lower(), normalise(phrase).lower()
    before = r"(?<![\d.])" if phrase[0].isdigit() else ""
    after = r"(?![\d]|\.\d)" if phrase[-1].isdigit() else ""
    if re.fullmatch(r"[a-z]+", phrase):
        before, after = r"\b", r"\b"
    return re.search(before + re.escape(phrase) + after, text) is not None


def check(row: dict, result: dict) -> bool:
    if row["type"] == "refusal":
        return result["refused"] == row["reason"] and result["usage"]["llm_calls"] == 0
    if result["outcome"] != "answered":
        return False
    if row["type"] == "tool":
        used = [c["result"]["specs_used"] for c in result["tool_calls"] if c["status"] == "ok"]
        if not any(all(u.get(k) == v for k, v in row["arguments"].items()) for u in used):
            return False
    return all(any(contains(result["answer"], option) for option in group) for group in row["expected"])


def judge(client, model: str, row: dict, text: str) -> float:
    """LLM-as-judge score, scaled to 0..1."""
    expected = "it does not know" if row["type"] == "unknown" else "; ".join(g[0] for g in row["expected"])
    reply = client.chat.completions.create(
        model=model, temperature=0, max_tokens=5, extra_body=NO_THINKING,
        messages=[{"role": "user", "content": JUDGE.format(question=row["question"], expected=expected, answer=text)}],
    )
    digit = re.search(r"[1-5]", reply.choices[0].message.content or "")
    return (int(digit.group()) - 1) / 4 if digit else 0.0


def rate(rows: list, key: str = "correct"):
    values = [r[key] for r in rows if r[key] is not None]
    return round(sum(values) / len(values), 3) if values else None


def percentile(values: list, q: float) -> float:
    return sorted(values)[min(len(values) - 1, int(q * len(values)))] if values else 0.0


def evaluate(rows: list, use_judge: bool = True, client=None, judge_model: str = None) -> dict:
    client, model = client or get_client(), settings.llm_model()
    results = []
    for row in rows:
        out = answer(row["question"], client=client, model=model)
        results.append({
            "id": row["id"], "type": row["type"], "lang": row["lang"], "correct": check(row, out), "judge": None,
            "latency_seconds": out["latency_seconds"], **out["usage"], "sources": out["sources"],
            "tools": [{"status": c["status"], "arguments": c["arguments"]} for c in out["tool_calls"]],
            "question": row["question"], "answer": out["answer"],
        })
        r = results[-1]
        print(f"{r['id']:<11} {'ok  ' if r['correct'] else 'FAIL'} {r['latency_seconds']:6.1f}s  "
              f"{r['answer'][:90]!r}", flush=True)
    asked = [r for r in results if r["type"] != "refusal"]
    if use_judge:  # after all the answers, so the judge does not disturb the latency measurement
        by_id = {row["id"]: row for row in rows}
        for r in asked:
            r["judge"] = judge(client, judge_model or model, by_id[r["id"]], r["answer"])
    latencies = [r["latency_seconds"] for r in asked]
    return {
        "summary": {
            "model": model,
            "questions": len(results),
            "quality": rate(asked),
            "quality_arabic": rate([r for r in asked if r["lang"] == "ar"]),
            "refusals": rate([r for r in results if r["type"] == "refusal"]),
            "judge": rate(asked, "judge"),
            "by_type": {t: rate([r for r in results if r["type"] == t]) for t in ("rag", "tool", "unknown", "refusal")},
            "latency_p50_seconds": round(percentile(latencies, 0.5), 2),
            "latency_p95_seconds": round(percentile(latencies, 0.95), 2),
            "latency_mean_seconds": round(sum(latencies) / max(1, len(latencies)), 2),
            "prompt_tokens_mean": round(sum(r["prompt_tokens"] for r in asked) / max(1, len(asked))),
            "generated_tokens_mean": round(sum(r["generated_tokens"] for r in asked) / max(1, len(asked))),
        },
        "results": results,
    }


def gate(summary: dict, thresholds: dict) -> list:
    """The missed thresholds, as readable lines. A metric that was not measured is not checked."""
    return [f"{name} = {summary[name]} is below {minimum}" for name, minimum in thresholds.items()
            if summary.get(name) is not None and summary[name] < minimum]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", type=Path, default=ROOT / "evals" / "golden.jsonl")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "evals" / "thresholds.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "eval.json")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--judge-model", help="model for the judge (default: the model under test)")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rows = [json.loads(line) for line in args.golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = time.time()
    report = evaluate(rows[: args.limit], not args.no_judge, judge_model=args.judge_model)
    missed = gate(report["summary"], json.loads(args.thresholds.read_text(encoding="utf-8")))
    report["summary"]["passed"] = not missed
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"{time.time() - start:.0f} s, report in {args.out}")
    print("GATE PASSED" if not missed else "GATE FAILED: " + "; ".join(missed))
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
