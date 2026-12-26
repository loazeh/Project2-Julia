"""Send traffic for the dashboards and the demo. Standard library only.

    python scripts/traffic.py ask --count 20                 # golden-set questions to the agent
    python scripts/traffic.py ask --count 20 --type tool     # only questions that need the price model
    python scripts/traffic.py predict --count 400            # normal phones to the price API
    python scripts/traffic.py predict --count 400 --shift    # phones with double RAM: PSI rises above 0.25
"""

import argparse
import csv
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def post(url: str, body: dict) -> str:
    """The outcome of one request: the agent's outcome, "ok", or the HTTP status."""
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read()).get("outcome", "ok")
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}"
    except OSError as error:
        return type(error).__name__


def phones(count: int, shift: bool) -> list:
    with open(ROOT / "data" / "test.csv", encoding="utf-8") as f:
        rows = random.sample(list(csv.DictReader(f)), count)
    bodies = [{k: float(v) if "." in v else int(v) for k, v in row.items() if k != "id"} for row in rows]
    for body in bodies:
        body["m_dep"], body["px_width"] = max(body["m_dep"], 0.05), max(body["px_width"], 100)
        if shift:
            body["ram"] *= 2
    return bodies


def questions(count: int, kind: str) -> list:
    lines = (ROOT / "evals" / "golden.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [r for r in map(json.loads, lines) if kind in ("all", r["type"])]
    return [{"question": random.choice(rows)["question"]} for _ in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=["ask", "predict"])
    parser.add_argument("--url", help="default: http://127.0.0.1:8080 for ask, http://127.0.0.1:8000 for predict")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--type", default="all", choices=["all", "rag", "tool", "unknown", "refusal"])
    parser.add_argument("--shift", action="store_true", help="predict only: simulate data drift")
    args = parser.parse_args()

    if args.target == "ask":
        url, bodies = (args.url or "http://127.0.0.1:8080") + "/ask", questions(args.count, args.type)
    else:
        url, bodies = (args.url or "http://127.0.0.1:8000") + "/predict", phones(args.count, args.shift)
    start = time.time()
    with ThreadPoolExecutor(args.parallel) as pool:
        outcomes = Counter(pool.map(lambda body: post(url, body), bodies))
    print(f"{len(bodies)} requests in {time.time() - start:.1f} s: {dict(outcomes)}")


if __name__ == "__main__":
    main()
