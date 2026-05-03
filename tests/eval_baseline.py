"""
Retrieval baseline evaluation.
Reads tests/eval_queries.jsonl, runs retrieve() for each query,
checks whether expected_source appears in top-1/3/5 results,
writes tests/eval_results_baseline.csv, and prints a summary table.
"""

import csv
import json
import os
import sys
from pathlib import Path

import boto3
from dotenv import load_dotenv

# ── Config ──────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

AWS_REGION        = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_KEY    = os.getenv("AWS_SECRET_ACCESS_KEY", "")
KB_ID             = os.getenv("KNOWLEDGE_BASE_ID", "")
NUM_RESULTS       = 10

QUERIES_FILE = Path(__file__).parent / "eval_queries.jsonl"
RESULTS_FILE = Path(__file__).parent / "eval_results_baseline.csv"

# ── AWS client ───────────────────────────────────────────────────────────────

def make_client():
    kwargs = {"region_name": AWS_REGION}
    if AWS_ACCESS_KEY_ID and AWS_SECRET_KEY:
        kwargs["aws_access_key_id"]     = AWS_ACCESS_KEY_ID
        kwargs["aws_secret_access_key"] = AWS_SECRET_KEY
    return boto3.client("bedrock-agent-runtime", **kwargs)


# ── Helpers ──────────────────────────────────────────────────────────────────

def uri_basename(uri: str) -> str:
    return uri.rstrip("/").split("/")[-1]


def normalize_name(name: str) -> str:
    """Normalize for comparison: lowercase, underscores→spaces, strip extension."""
    name = os.path.splitext(name)[0]   # remove .pdf / .xlsx / .txt etc.
    name = name.lower()
    name = name.replace("_", " ")
    return name


def extract_uri(location: dict) -> str:
    if not location:
        return ""
    s3 = location.get("s3Location", {})
    if "uri" in s3:
        return s3["uri"]
    if "bucketName" in s3 and "objectKey" in s3:
        return f"s3://{s3['bucketName']}/{s3['objectKey']}"
    return location.get("uri", "")


def retrieve(client, query: str) -> list[dict]:
    """Returns list of {uri, filename, score} sorted by score desc."""
    resp = client.retrieve(
        knowledgeBaseId=KB_ID,
        retrievalQuery={"text": query},
        retrievalConfiguration={
            "vectorSearchConfiguration": {"numberOfResults": NUM_RESULTS}
        },
    )
    results = []
    for item in resp.get("retrievalResults", []):
        uri      = extract_uri(item.get("location", {}))
        score    = item.get("score", 0.0)
        filename = uri_basename(uri)
        results.append({"uri": uri, "filename": filename, "score": score})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def hit(results: list[dict], expected: str, top_k: int) -> bool:
    expected_norm = normalize_name(expected)
    for r in results[:top_k]:
        if normalize_name(r["filename"]) == expected_norm:
            return True
    return False


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    if not KB_ID:
        sys.exit("ERROR: KNOWLEDGE_BASE_ID not set in .env")

    queries = []
    with open(QUERIES_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))

    print(f"Loaded {len(queries)} queries from {QUERIES_FILE.name}")
    print(f"Knowledge Base: {KB_ID}  |  region: {AWS_REGION}  |  top-k: {NUM_RESULTS}\n")

    client  = make_client()
    records = []

    for i, q in enumerate(queries, 1):
        query    = q["query"]
        expected = q["expected_source"]
        category = q.get("category", "")

        print(f"[{i:02d}/{len(queries)}] {query!r}  ->  expected: {expected}")

        results = retrieve(client, query)

        h1  = hit(results, expected, 1)  if expected else None
        h3  = hit(results, expected, 3)  if expected else None
        h5  = hit(results, expected, 5)  if expected else None
        top_score    = round(results[0]["score"], 4) if results else 0.0
        top_1_source = results[0]["filename"] if results else ""
        top_3_sources = " | ".join(r["filename"] for r in results[:3])
        top_5_sources = " | ".join(r["filename"] for r in results[:5])

        status = "  HIT@1" if h1 else ("  HIT@3" if h3 else ("  HIT@5" if h5 else ("  N/A" if h1 is None else "  MISS")))
        print(f"       top-1: {top_1_source}  score={top_score}{status}\n")

        records.append({
            "query":         query,
            "category":      category,
            "expected_source": expected,
            "hit_at_1":      h1,
            "hit_at_3":      h3,
            "hit_at_5":      h5,
            "top_score":     top_score,
            "top_1_source":  top_1_source,
            "top_3_sources": top_3_sources,
            "top_5_sources": top_5_sources,
        })

    # ── Write CSV ────────────────────────────────────────────────────────────

    fieldnames = [
        "query", "category", "expected_source",
        "hit_at_1", "hit_at_3", "hit_at_5",
        "top_score", "top_1_source", "top_3_sources", "top_5_sources",
    ]
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Results written to {RESULTS_FILE}\n")

    # ── Summary table ────────────────────────────────────────────────────────

    categories = sorted({r["category"] for r in records})

    col_w = max(len(c) for c in categories + ["TOTAL"]) + 2
    header = f"{'Category':<{col_w}}  {'N':>4}  {'Hit@1':>6}  {'Hit@3':>6}  {'Hit@5':>6}  {'AvgScore':>9}"
    print(header)
    print("-" * len(header))

    def summarise(rows):
        scored = [r for r in rows if r["hit_at_1"] is not None]
        n      = len(rows)
        ns     = len(scored)
        h1   = sum(1 for r in scored if r["hit_at_1"]) / ns * 100 if ns else 0
        h3   = sum(1 for r in scored if r["hit_at_3"]) / ns * 100 if ns else 0
        h5   = sum(1 for r in scored if r["hit_at_5"]) / ns * 100 if ns else 0
        avg  = sum(r["top_score"] for r in rows) / n if n else 0
        return n, h1, h3, h5, avg

    for cat in categories:
        rows        = [r for r in records if r["category"] == cat]
        n, h1, h3, h5, avg = summarise(rows)
        print(f"{cat:<{col_w}}  {n:>4}  {h1:>5.0f}%  {h3:>5.0f}%  {h5:>5.0f}%  {avg:>9.4f}")

    print("-" * len(header))
    n, h1, h3, h5, avg = summarise(records)
    print(f"{'TOTAL':<{col_w}}  {n:>4}  {h1:>5.0f}%  {h3:>5.0f}%  {h5:>5.0f}%  {avg:>9.4f}")


if __name__ == "__main__":
    main()
