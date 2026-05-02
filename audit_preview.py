import json
import requests
from collections import Counter, defaultdict

URL = "http://119.160.105.200/api/chatbot/articles"
AUTH = ("admin", "Kms@Hub$ecure2025!")

print("Fetching API...")
resp = requests.get(URL, auth=AUTH, timeout=120)
data = resp.json()

result = data["result"]
articles = result["articles"]

print("\n=== PAGINATION ===")
print(f"  total_records:    {result.get('total_records')}")
print(f"  returned_records: {result.get('returned_records')}")
print(f"  offset:           {result.get('offset')}")
print(f"  limit:            {result.get('limit')}")
print(f"  actual articles:  {len(articles)}")

print("\n=== ARTICLE FIELD NAMES ===")
all_keys = set()
for a in articles:
    all_keys.update(a.keys())
print(f"  {sorted(all_keys)}")

print("\n=== FIELD PRESENCE (out of total articles) ===")
for key in sorted(all_keys):
    present = sum(1 for a in articles if a.get(key) not in [None, "", [], {}])
    print(f"  {key:30s} filled: {present}/{len(articles)}")

print("\n=== TEXT FIELD STATS ===")
text_lengths = [len(a.get("text", "") or "") for a in articles]
empty_text = sum(1 for t in text_lengths if t == 0)
print(f"  empty text:       {empty_text}/{len(articles)}")
print(f"  avg text length:  {sum(text_lengths)//len(text_lengths)} chars")
print(f"  max text length:  {max(text_lengths)} chars")
print(f"  min text length:  {min(text_lengths)} chars")

print("\n=== ATTACHMENT STATS ===")
has_att = sum(1 for a in articles if a.get("attachments"))
no_att  = len(articles) - has_att
print(f"  with attachments: {has_att}")
print(f"  no attachments:   {no_att}")

att_counts = Counter(len(a.get("attachments", [])) for a in articles)
print(f"  attachment count distribution: {dict(sorted(att_counts.items()))}")

content_types = Counter()
for a in articles:
    for att in a.get("attachments", []):
        content_types[att.get("content_type", "unknown")] += 1
print(f"  content types: {dict(content_types)}")

print("\n=== ARTICLES WITH NEITHER TEXT NOR ATTACHMENTS ===")
empty_both = [a["number"] for a in articles
              if not (a.get("text") or "").strip() and not a.get("attachments")]
print(f"  count: {len(empty_both)}")
if empty_both:
    print(f"  numbers: {empty_both[:20]}")

print("\n=== KNOWLEDGE_BASE VALUES (taxonomy) ===")
kb_counter = Counter(a.get("knowledge_base", "MISSING") for a in articles)
for kb, count in sorted(kb_counter.items(), key=lambda x: -x[1]):
    print(f"  [{count:3d}]  {kb}")

print("\n=== KNOWLEDGE_BASE DEPTH (> separator count) ===")
depth_counter = Counter(a.get("knowledge_base","").count(">") for a in articles)
print(f"  {dict(sorted(depth_counter.items()))}")

print("\n=== DATE RANGE ===")
dates = [a.get("lastUpdate","") for a in articles if a.get("lastUpdate")]
dates.sort()
print(f"  oldest: {dates[0]}")
print(f"  newest: {dates[-1]}")

print("\n=== SYS_ID PREFIX PATTERNS ===")
prefixes = Counter(a.get("sys_id","").split("-")[0] for a in articles)
print(f"  {dict(prefixes)}")

print("\n=== SAMPLE ARTICLES (first 3, truncated text) ===")
for a in articles[:3]:
    print(f"\n  number:      {a.get('number')}")
    print(f"  short_desc:  {a.get('short_description')}")
    print(f"  kb:          {a.get('knowledge_base')}")
    print(f"  text[:150]:  {str(a.get('text',''))[:150].strip()!r}")
    print(f"  attachments: {[x.get('file_name') for x in a.get('attachments',[])]}")
