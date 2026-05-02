"""
Standalone data audit script for the ServiceNow articles API.
Reads credentials from environment variables SERVICENOW_USERNAME and SERVICENOW_PASSWORD.
Saves all output inside data_audit_output/.
"""

import os
import json
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime

import requests

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_URL  = "http://119.160.105.200/api/chatbot/articles"
OUT_DIR  = Path("data_audit_output")
LARGE_TEXT_THRESHOLD  = 100_000   # chars
HTML_HEAVY_THRESHOLD  = 0.10      # >10% of text is HTML tags

# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------
USERNAME = os.environ.get("SERVICENOW_USERNAME")
PASSWORD = os.environ.get("SERVICENOW_PASSWORD")

if not USERNAME or not PASSWORD:
    print("ERROR: Set SERVICENOW_USERNAME and SERVICENOW_PASSWORD environment variables.")
    sys.exit(1)

OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------
print("Fetching API data...")
resp = requests.get(API_URL, auth=(USERNAME, PASSWORD), timeout=120)
resp.raise_for_status()
raw = resp.json()

with open(OUT_DIR / "raw_articles.json", "w", encoding="utf-8") as f:
    json.dump(raw, f, indent=2, ensure_ascii=False)
print(f"  Saved raw_articles.json ({os.path.getsize(OUT_DIR / 'raw_articles.json'):,} bytes)")

result   = raw["result"]
articles = result["articles"]
total    = len(articles)
print(f"  {total} articles loaded")

# ---------------------------------------------------------------------------
# Helper: HTML detection
# ---------------------------------------------------------------------------
def html_ratio(text):
    if not text:
        return 0.0
    tags = len(re.findall(r"<[^>]+>", text))
    # rough estimate: average tag length 10 chars
    return (tags * 10) / max(len(text), 1)

def strip_html(text):
    return re.sub(r"<[^>]+>", " ", text or "").strip()

# ---------------------------------------------------------------------------
# 1. articles_metadata.csv
# ---------------------------------------------------------------------------
meta_rows = []
for a in articles:
    text_raw   = a.get("text") or ""
    text_plain = strip_html(text_raw)
    meta_rows.append({
        "number":            a.get("number", ""),
        "sys_id":            a.get("sys_id", ""),
        "short_description": a.get("short_description", ""),
        "knowledge_base":    a.get("knowledge_base", ""),
        "lastUpdate":        a.get("lastUpdate", ""),
        "text_raw_len":      len(text_raw),
        "text_plain_len":    len(text_plain),
        "text_is_empty":     int(not text_plain.strip()),
        "html_ratio":        round(html_ratio(text_raw), 4),
        "is_html_heavy":     int(html_ratio(text_raw) > HTML_HEAVY_THRESHOLD),
        "is_large_text":     int(len(text_plain) > LARGE_TEXT_THRESHOLD),
        "attachment_count":  len(a.get("attachments") or []),
        "has_text":          int(bool(text_plain.strip())),
        "has_attachments":   int(bool(a.get("attachments"))),
    })

_write_csv = lambda path, rows, fieldnames: (
    open(path, "w", newline="", encoding="utf-8")
)

with open(OUT_DIR / "articles_metadata.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
    w.writeheader()
    w.writerows(meta_rows)
print("  Saved articles_metadata.csv")

# ---------------------------------------------------------------------------
# 2. category_hierarchy.csv
# ---------------------------------------------------------------------------
hier_rows = []
kb_counter = Counter(a.get("knowledge_base", "MISSING") for a in articles)
for kb, count in sorted(kb_counter.items(), key=lambda x: -x[1]):
    parts = [p.strip() for p in kb.split(">")]
    hier_rows.append({
        "knowledge_base": kb,
        "article_count":  count,
        "depth":          len(parts),
        "level1":         parts[0] if len(parts) > 0 else "",
        "level2":         parts[1] if len(parts) > 1 else "",
        "level3":         parts[2] if len(parts) > 2 else "",
    })

with open(OUT_DIR / "category_hierarchy.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(hier_rows[0].keys()))
    w.writeheader()
    w.writerows(hier_rows)
print("  Saved category_hierarchy.csv")

# ---------------------------------------------------------------------------
# 3. attachments_metadata.csv
# ---------------------------------------------------------------------------
att_rows = []
for a in articles:
    for att in (a.get("attachments") or []):
        att_rows.append({
            "article_number":    a.get("number", ""),
            "article_sys_id":    a.get("sys_id", ""),
            "short_description": a.get("short_description", ""),
            "knowledge_base":    a.get("knowledge_base", ""),
            "file_name":         att.get("file_name", ""),
            "content_type":      att.get("content_type", ""),
            "size_bytes":        att.get("size_bytes", 0),
            "size_kb":           round((att.get("size_bytes") or 0) / 1024, 2),
            "download_url":      att.get("download_url", ""),
            "is_video":          int((att.get("content_type") or "").startswith("video/")),
        })

with open(OUT_DIR / "attachments_metadata.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(att_rows[0].keys()))
    w.writeheader()
    w.writerows(att_rows)
print("  Saved attachments_metadata.csv")

# ---------------------------------------------------------------------------
# 4. largest_attachments.csv  (top 30 by size)
# ---------------------------------------------------------------------------
sorted_atts = sorted(att_rows, key=lambda x: x["size_bytes"], reverse=True)[:30]
with open(OUT_DIR / "largest_attachments.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(att_rows[0].keys()))
    w.writeheader()
    w.writerows(sorted_atts)
print("  Saved largest_attachments.csv")

# ---------------------------------------------------------------------------
# 5. data_quality_issues.csv
# ---------------------------------------------------------------------------
issue_rows = []

def add_issue(number, sys_id, short_desc, issue_type, detail):
    issue_rows.append({
        "article_number":    number,
        "sys_id":            sys_id,
        "short_description": short_desc,
        "issue_type":        issue_type,
        "detail":            detail,
    })

# Empty articles (no text, no attachments)
for a in articles:
    text_plain = strip_html(a.get("text") or "")
    has_att    = bool(a.get("attachments"))
    if not text_plain.strip() and not has_att:
        add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                  "EMPTY_ARTICLE", "No text and no attachments")

# Empty text but has attachments
for a in articles:
    text_plain = strip_html(a.get("text") or "")
    if not text_plain.strip() and a.get("attachments"):
        add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                  "TEXT_EMPTY_ATTACHMENT_ONLY", "Text is empty; content only in attachments")

# Very large text fields
for a in articles:
    text_plain = strip_html(a.get("text") or "")
    if len(text_plain) > LARGE_TEXT_THRESHOLD:
        add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                  "LARGE_TEXT", f"Plain text length: {len(text_plain):,} chars")

# HTML-heavy text
for a in articles:
    ratio = html_ratio(a.get("text") or "")
    if ratio > HTML_HEAVY_THRESHOLD and (a.get("text") or ""):
        add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                  "HTML_HEAVY", f"HTML ratio: {ratio:.2%}")

# Video attachments
for a in articles:
    for att in (a.get("attachments") or []):
        if (att.get("content_type") or "").startswith("video/"):
            add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                      "VIDEO_ATTACHMENT", f"{att['file_name']} ({att['content_type']})")

# Duplicate sys_id
sys_id_counter = Counter(a.get("sys_id","") for a in articles)
for a in articles:
    if sys_id_counter[a.get("sys_id","")] > 1:
        add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                  "DUPLICATE_SYS_ID", f"sys_id appears {sys_id_counter[a['sys_id']]} times")

# Duplicate number
num_counter = Counter(a.get("number","") for a in articles)
for a in articles:
    if num_counter[a.get("number","")] > 1:
        add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                  "DUPLICATE_NUMBER", f"number appears {num_counter[a['number']]} times")

# Duplicate short_description
desc_counter = Counter(a.get("short_description","") for a in articles)
for a in articles:
    if desc_counter[a.get("short_description","")] > 1:
        add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                  "DUPLICATE_SHORT_DESC", f"short_description appears {desc_counter[a['short_description']]} times")

# Articles with 10+ attachments
for a in articles:
    cnt = len(a.get("attachments") or [])
    if cnt >= 10:
        add_issue(a["number"], a["sys_id"], a.get("short_description",""),
                  "MANY_ATTACHMENTS", f"{cnt} attachments on one article")

with open(OUT_DIR / "data_quality_issues.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["article_number","sys_id","short_description","issue_type","detail"])
    w.writeheader()
    w.writerows(issue_rows)
print("  Saved data_quality_issues.csv")

# ---------------------------------------------------------------------------
# 6. field_coverage.csv
# ---------------------------------------------------------------------------
all_keys = sorted({k for a in articles for k in a.keys()})
fc_rows  = []
for key in all_keys:
    filled   = sum(1 for a in articles if a.get(key) not in [None, "", [], {}])
    missing  = total - filled
    fc_rows.append({
        "field":        key,
        "filled":       filled,
        "missing":      missing,
        "coverage_pct": round(filled / total * 100, 2),
    })

with open(OUT_DIR / "field_coverage.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["field","filled","missing","coverage_pct"])
    w.writeheader()
    w.writerows(fc_rows)
print("  Saved field_coverage.csv")

# ---------------------------------------------------------------------------
# 7. text_length_distribution.csv
# ---------------------------------------------------------------------------
buckets = [
    ("0 (empty)",        0,         0),
    ("1–500",            1,         500),
    ("501–2000",         501,       2_000),
    ("2001–10000",       2_001,     10_000),
    ("10001–50000",      10_001,    50_000),
    ("50001–100000",     50_001,    100_000),
    ("100001–500000",    100_001,   500_000),
    ("500001–1000000",   500_001,   1_000_000),
    ("1000001+",         1_000_001, 999_999_999),
]

bucket_counts = Counter()
for a in articles:
    length = len(strip_html(a.get("text") or ""))
    for label, lo, hi in buckets:
        if lo <= length <= hi:
            bucket_counts[label] += 1
            break

tld_rows = [
    {"bucket": label, "article_count": bucket_counts.get(label, 0)}
    for label, _, _ in buckets
]

with open(OUT_DIR / "text_length_distribution.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["bucket","article_count"])
    w.writeheader()
    w.writerows(tld_rows)
print("  Saved text_length_distribution.csv")

# ---------------------------------------------------------------------------
# 8. summary.json
# ---------------------------------------------------------------------------
content_overlap = {
    "text_only":           sum(1 for m in meta_rows if m["has_text"] and not m["has_attachments"]),
    "attachments_only":    sum(1 for m in meta_rows if not m["has_text"] and m["has_attachments"]),
    "both_text_and_att":   sum(1 for m in meta_rows if m["has_text"] and m["has_attachments"]),
    "neither":             sum(1 for m in meta_rows if not m["has_text"] and not m["has_attachments"]),
}

issue_type_counts = Counter(r["issue_type"] for r in issue_rows)

content_type_counts = Counter(r["content_type"] for r in att_rows)

summary = {
    "generated_at": datetime.utcnow().isoformat() + "Z",
    "api_url": API_URL,
    "pagination": {
        "total_records":    result.get("total_records"),
        "returned_records": result.get("returned_records"),
        "offset":           result.get("offset"),
        "limit":            result.get("limit"),
    },
    "totals": {
        "articles":           total,
        "total_attachments":  len(att_rows),
    },
    "content_breakdown": content_overlap,
    "text_stats": {
        "articles_with_text":       sum(m["has_text"]        for m in meta_rows),
        "articles_empty_text":      sum(m["text_is_empty"]   for m in meta_rows),
        "articles_html_heavy":      sum(m["is_html_heavy"]   for m in meta_rows),
        "articles_large_text":      sum(m["is_large_text"]   for m in meta_rows),
        "max_plain_text_chars":     max(m["text_plain_len"]  for m in meta_rows),
        "avg_plain_text_chars":     int(sum(m["text_plain_len"] for m in meta_rows) / total),
    },
    "attachment_stats": {
        "articles_with_attachments": sum(m["has_attachments"] for m in meta_rows),
        "total_attachment_files":    len(att_rows),
        "video_attachments":         sum(r["is_video"] for r in att_rows),
        "content_type_breakdown":    dict(content_type_counts),
        "total_size_bytes":          sum(r["size_bytes"] for r in att_rows),
        "total_size_mb":             round(sum(r["size_bytes"] for r in att_rows) / 1024 / 1024, 2),
        "attachment_count_distribution": dict(sorted(
            Counter(m["attachment_count"] for m in meta_rows).items()
        )),
    },
    "taxonomy": {
        "unique_knowledge_bases": len(kb_counter),
        "depth_distribution":     dict(sorted(Counter(
            a.get("knowledge_base","").count(">") for a in articles
        ).items())),
        "top_categories":         [
            {"knowledge_base": kb, "count": c}
            for kb, c in kb_counter.most_common(10)
        ],
    },
    "date_range": {
        "oldest": min(a.get("lastUpdate","") for a in articles if a.get("lastUpdate")),
        "newest": max(a.get("lastUpdate","") for a in articles if a.get("lastUpdate")),
    },
    "duplicates": {
        "duplicate_sys_ids":            sum(1 for v in sys_id_counter.values() if v > 1),
        "duplicate_numbers":            sum(1 for v in num_counter.values() if v > 1),
        "duplicate_short_descriptions": sum(1 for v in desc_counter.values() if v > 1),
    },
    "data_quality_issue_counts": dict(issue_type_counts),
    "output_files": [
        "raw_articles.json",
        "summary.json",
        "articles_metadata.csv",
        "category_hierarchy.csv",
        "attachments_metadata.csv",
        "largest_attachments.csv",
        "data_quality_issues.csv",
        "field_coverage.csv",
        "text_length_distribution.csv",
    ],
}

with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("  Saved summary.json")

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
print(f"\nAudit complete. All files saved to: {OUT_DIR.resolve()}")
print(f"  Total issues found: {len(issue_rows)} across {len(issue_type_counts)} issue types")
