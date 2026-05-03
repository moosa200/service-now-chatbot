"""
Full-pipeline retrieval evaluation.
Calls retrieve_only() for each query and checks:
  - Hit@1 / Hit@3 / Hit@5  (expected source appears in returned chunks)
  - answer_scope matches expected
  - retrieval_strategy matches expected
Writes eval_results_pipeline.csv and prints a summary table.
"""

import asyncio
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from app.services.bedrock_service import BedrockService

QUERIES_FILE = Path(__file__).parent / "eval_queries.jsonl"
RESULTS_FILE = Path(__file__).parent / "eval_results_pipeline.csv"


def _normalize(name: str) -> str:
    name = os.path.splitext(name)[0]
    return name.lower().replace("_", " ").replace("-", " ").strip()


def _hit(chunks, expected: str, top_k: int) -> bool:
    if not expected:
        return False
    exp_norm  = _normalize(expected)
    is_tkt    = expected.upper().startswith("TKT-")
    tkt_upper = expected.upper() if is_tkt else ""

    for chunk in chunks[:top_k]:
        if is_tkt:
            if (chunk.get("article_num") or "").upper() == tkt_upper:
                return True
        uri      = chunk.get("uri") or ""
        filename = uri.rstrip("/").split("/")[-1]
        if _normalize(filename) == exp_norm:
            return True
        title = chunk.get("title") or ""
        if _normalize(title) == exp_norm:
            return True
    return False


async def run():
    service = BedrockService()

    queries = []
    with open(QUERIES_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    print(f"Loaded {len(queries)} queries\n")
    records = []

    for i, q in enumerate(queries, 1):
        query        = q["query"]
        expected     = q.get("expected_source") or ""
        category     = q.get("category", "")
        exp_scope    = q.get("answer_scope") or ""
        exp_strategy = q.get("retrieval_strategy") or ""

        print(f"[{i:02d}/{len(queries)}] {query!r}")

        try:
            result = await service.retrieve_only(question=query)
        except Exception as e:
            print(f"  ERROR: {e}\n")
            records.append({
                "query": query, "category": category,
                "expected_source": expected,
                "hit_at_1": False, "hit_at_3": False, "hit_at_5": False,
                "scope_match": "", "strategy_match": "",
                "actual_scope": "ERROR", "actual_strategy": "ERROR",
                "top_1_source": "", "error": str(e),
            })
            continue

        chunks          = result.get("chunks", [])
        actual_scope    = result.get("answer_scope", "")
        actual_strategy = result.get("retrieval_strategy", "")

        h1 = _hit(chunks, expected, 1) if expected else None
        h3 = _hit(chunks, expected, 3) if expected else None
        h5 = _hit(chunks, expected, 5) if expected else None

        scope_match    = (actual_scope == exp_scope)       if exp_scope    else None
        strategy_match = (actual_strategy == exp_strategy) if exp_strategy else None

        top_src = ""
        if chunks:
            uri     = chunks[0].get("uri") or ""
            top_src = uri.rstrip("/").split("/")[-1] or chunks[0].get("title") or ""

        ret_status = (
            "HIT@1" if h1 else
            ("HIT@3" if h3 else ("HIT@5" if h5 else "MISS"))
        ) if expected else "N/A"

        scope_str  = f"scope={actual_scope}[{'ok' if scope_match else 'WRONG' if scope_match is False else 'n/a'}]"
        strat_str  = f"strategy={actual_strategy}[{'ok' if strategy_match else 'WRONG' if strategy_match is False else 'n/a'}]"
        print(f"  {ret_status} | {scope_str} | {strat_str}")
        print(f"  top-1: {top_src}\n")

        records.append({
            "query":           query,
            "category":        category,
            "expected_source": expected,
            "hit_at_1":        h1,
            "hit_at_3":        h3,
            "hit_at_5":        h5,
            "scope_match":     scope_match,
            "strategy_match":  strategy_match,
            "actual_scope":    actual_scope,
            "actual_strategy": actual_strategy,
            "top_1_source":    top_src,
            "error":           "",
        })

    # ── Write CSV ─────────────────────────────────────────────────────────────
    fieldnames = [
        "query", "category", "expected_source",
        "hit_at_1", "hit_at_3", "hit_at_5",
        "scope_match", "strategy_match",
        "actual_scope", "actual_strategy",
        "top_1_source", "error",
    ]
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Results → {RESULTS_FILE}\n")

    # ── Summary table ─────────────────────────────────────────────────────────
    categories = sorted({r["category"] for r in records if r["category"]})
    col_w      = max((len(c) for c in categories + ["TOTAL"]), default=5) + 2

    header = (
        f"{'Category':<{col_w}}  {'N':>4}  "
        f"{'Hit@1':>6}  {'Hit@3':>6}  {'Hit@5':>6}  "
        f"{'Scope%':>7}  {'Strat%':>7}"
    )
    print(header)
    print("-" * len(header))

    def _summarise(rows):
        ret_rows   = [r for r in rows if r["hit_at_1"] is not None]
        scope_rows = [r for r in rows if r["scope_match"] is not None]
        strat_rows = [r for r in rows if r["strategy_match"] is not None]
        h1  = sum(1 for r in ret_rows   if r["hit_at_1"])       / len(ret_rows)   * 100 if ret_rows   else 0
        h3  = sum(1 for r in ret_rows   if r["hit_at_3"])       / len(ret_rows)   * 100 if ret_rows   else 0
        h5  = sum(1 for r in ret_rows   if r["hit_at_5"])       / len(ret_rows)   * 100 if ret_rows   else 0
        sc  = sum(1 for r in scope_rows if r["scope_match"])    / len(scope_rows) * 100 if scope_rows else 0
        st  = sum(1 for r in strat_rows if r["strategy_match"]) / len(strat_rows) * 100 if strat_rows else 0
        return len(rows), h1, h3, h5, sc, st

    for cat in categories:
        rows = [r for r in records if r["category"] == cat]
        n, h1, h3, h5, sc, st = _summarise(rows)
        print(f"{cat:<{col_w}}  {n:>4}  {h1:>5.0f}%  {h3:>5.0f}%  {h5:>5.0f}%  {sc:>6.0f}%  {st:>6.0f}%")

    print("-" * len(header))
    n, h1, h3, h5, sc, st = _summarise(records)
    print(f"{'TOTAL':<{col_w}}  {n:>4}  {h1:>5.0f}%  {h3:>5.0f}%  {h5:>5.0f}%  {sc:>6.0f}%  {st:>6.0f}%")


if __name__ == "__main__":
    asyncio.run(run())
