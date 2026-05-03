"""
Classification accuracy evaluation.
Calls classify_query_metadata() for each query that has expected
classification fields (product, section, retrieval_strategy, answer_scope)
and checks whether the classifier returns the right values.
Writes eval_results_classification.csv and prints a summary.
"""

import asyncio
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from app.services.bedrock_service import BedrockService

QUERIES_FILE = Path(__file__).parent / "eval_queries.jsonl"
RESULTS_FILE = Path(__file__).parent / "eval_results_classification.csv"

FIELDS = ["product", "section", "retrieval_strategy", "answer_scope"]


async def run():
    service = BedrockService()

    queries = []
    with open(QUERIES_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                q = json.loads(line)
                if any(q.get(field) for field in FIELDS):
                    queries.append(q)

    print(f"Loaded {len(queries)} queries with classification expectations\n")
    records = []

    for i, q in enumerate(queries, 1):
        query = q["query"]
        print(f"[{i:02d}/{len(queries)}] {query!r}")

        try:
            result = await service.classify_query_metadata(query)
        except Exception as e:
            print(f"  ERROR: {e}\n")
            continue

        row = {
            "query":       query,
            "category":    q.get("category", ""),
            "all_correct": True,
        }

        for field in FIELDS:
            expected = q.get(field)
            actual   = result.get(field)
            if expected is not None:
                match = str(expected).lower().strip() == str(actual or "").lower().strip()
                if not match:
                    row["all_correct"] = False
            else:
                match = None
            row[f"expected_{field}"] = expected
            row[f"actual_{field}"]   = actual
            row[f"{field}_match"]    = match

        status = "OK" if row["all_correct"] else "FAIL"
        wrong  = [f for f in FIELDS if row.get(f"{f}_match") is False]
        print(f"  {status}{(' | wrong: ' + ', '.join(wrong)) if wrong else ''}")
        for field in FIELDS:
            if q.get(field) is not None:
                m = "ok" if row[f"{field}_match"] else "WRONG"
                print(f"    {field:20s} expected={str(q.get(field)):20s} actual={str(result.get(field)):20s} [{m}]")
        print()

        records.append(row)

    # ── Write CSV ─────────────────────────────────────────────────────────────
    fieldnames = ["query", "category", "all_correct"]
    for f in FIELDS:
        fieldnames += [f"expected_{f}", f"actual_{f}", f"{f}_match"]

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    print(f"Results → {RESULTS_FILE}\n")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("SUMMARY")
    print("-" * 50)
    for field in FIELDS:
        field_rows = [r for r in records if r.get(f"{field}_match") is not None]
        if field_rows:
            correct = sum(1 for r in field_rows if r[f"{field}_match"])
            acc     = correct / len(field_rows) * 100
            print(f"  {field:20s}  {acc:5.0f}%  ({correct}/{len(field_rows)} correct)")

    print("-" * 50)
    overall = [r for r in records if r.get("all_correct") is not None]
    if overall:
        all_correct = sum(1 for r in overall if r["all_correct"])
        all_acc     = all_correct / len(overall) * 100
        print(f"  {'all fields':20s}  {all_acc:5.0f}%  ({all_correct}/{len(overall)} queries fully correct)")

    # ── Per-category breakdown ─────────────────────────────────────────────────
    categories = sorted({r["category"] for r in records if r["category"]})
    if len(categories) > 1:
        print("\nPER-CATEGORY  (all fields correct)")
        for cat in categories:
            cat_rows = [r for r in records if r["category"] == cat]
            n        = len(cat_rows)
            correct  = sum(1 for r in cat_rows if r["all_correct"])
            print(f"  {cat:<25s}  {correct}/{n}")


if __name__ == "__main__":
    asyncio.run(run())
