# Metadata Decision Note
**Source reviewed:** `sync.py` (current ingestion script)
**Based on:** sync.py code analysis + data_audit_output/ findings
**Status:** Pre-implementation reference — do not modify sync.py yet

---

## 1. Reliable Fields (safe for strict filtering)

These fields are populated for every article, never empty, and derived directly
from the API with no transformations that alter meaning.

| Field in metadata | Source in API | Why reliable |
|---|---|---|
| `article_number` | `number` | 100% coverage, unique, always `TKT-NNN` format |
| `knowledge_base` | `knowledge_base` | 100% coverage, full path string stored as-is |
| `main_category` | first segment of `knowledge_base` | Always non-empty; correctly split |
| `source_type` | hardcoded `"article"` or `"attachment"` | Set by code, never missing |
| `updated_at` | `lastUpdate` | 100% API coverage, ISO format |
| `file_type` | derived from `file_name` extension | Reliable for attachments; always `"txt"` for article text files |
| `content_type` | attachment field / hardcoded for text | Reliable for attachments; `"text/plain"` for article text files |

These can be used in Bedrock metadata filters with confidence.

---

## 2. Risky Fields (unreliable for strict filtering)

These fields are present in the code but have correctness or consistency problems
that make strict equality filters on them unsafe.

### `section`

**Problem:** Semantic meaning differs by taxonomy depth.
- Depth-1 articles (`Process Repository > Billing`): `section = "Billing"` — the actual domain
- Depth-2 articles (`Process Repository > Products > GSM`): `section = "Products"` — a grouping word, not the domain
- Flat articles (`Supporting Documents`, `Portal Links`): `section` key **absent entirely** from metadata JSON (stripped by `clean_attrs`)

A filter `section = "Billing"` works for 14 articles. A filter `section = "Products"` returns all 72 product articles mixed. A filter checking section existence silently excludes 44 flat-category articles.

**Do not use `section` as a reliable filter until it is redesigned.**

### `sub_category`

**Problem:** Only populated for 72 depth-2 articles. For the other 144 articles, the key is absent from metadata JSON (stripped). A filter `sub_category = "GSM"` correctly narrows to GSM articles, but absence of the key for non-GSM articles makes it unsafe for "not GSM" exclusion logic.

**Safe only as a positive-match filter for depth-2 product articles.**

### `article_id`

**Problem:** Stores the API `sys_id` value under a different name. Any downstream code that joins on `sys_id` will not find it under `article_id`. The field value is correct; the key name is wrong relative to the API.

---

## 3. Hint-Only Fields (useful for ranking or display, not filtering)

These fields have meaningful values but are too inconsistent or heuristic-derived
to trust as strict filter conditions.

### `product`

Derived heuristically. Reliable when `section == "Products"` (72 articles — the
taxonomy drives the value). Unreliable for non-Products articles where
`detect_product()` runs keyword matching on the title only. Many process articles
(Billing, Onboarding, etc.) have `product = None` which the `clean_attrs` filter
then strips entirely.

Use as a ranking hint, not a strict filter. Do not assume `product` absent means
"not a product article" — it may mean product detection failed.

### `product_tags`

Only populated when `product == "multiproducts"`. Absent from metadata for 99%+
of all articles. Currently non-functional as a retrieval signal at scale.

Use only for multiproduct display disambiguation, not for filtering.

### `word_count`

Present only on article text metadata, not attachment metadata. Computed after
HTML stripping. Useful for ranking (prefer articles with more content) but not
for filtering.

### `title`

Stores `short_description` (renamed). The value is correct and `short_description`
has 100% API coverage. However, the key name `title` differs from the API field
name. Safe to use as a display and BM25 hint. Do not use for strict equality
matching (duplicates exist: two pairs with identical `short_description`).

---

## 4. Changes Likely Needed Later

These are metadata gaps that will need to be addressed before the retrieval layer
is reliable. No code changes yet.

### 4a. Replace `section` / `sub_category` with consistent `kb_level1/2/3`

`parse_knowledge_base()` should produce flat, depth-indexed fields rather than
positional semantic fields:
```
kb_level1  = "Process Repository"      # always the root
kb_level2  = "Products"                # second segment, or ""
kb_level3  = "GSM"                     # third segment, or ""
kb_domain  = "GSM"                     # the actual leaf domain, regardless of depth
```
`kb_domain` (the rightmost non-empty segment) is the most useful single filter
field. It is unambiguous at every depth level.

### 4b. Stop stripping empty-string fields from metadata

`clean_attrs` must preserve all schema-defined keys, using explicit `null` or a
sentinel value (`""` or `"none"`) rather than omitting them. Absent keys break
filter expressions that expect a consistent schema.

### 4c. Align field names with the API

Rename `article_id → sys_id`, `title → short_description`, `updated_at → lastUpdate`
to match the raw API field names exactly. This simplifies debugging and makes the
metadata schema self-documenting against the source.

### 4d. Add `is_attachment_only` flag

51 articles have no text and rely entirely on attachment extraction. A boolean
flag `has_text_content: true/false` on the article metadata lets retrieval code
and the backend distinguish between articles where the `.txt` file has content
vs those where all substance is in attachments.

### 4e. Add `kb_domain` as a single normalized domain field

Consolidates the `section` vs `sub_category` ambiguity into one reliable string.
Should be the rightmost meaningful segment of the `knowledge_base` path.
Examples: `"GSM"`, `"Billing"`, `"Onboarding Processes"`, `"Supporting Documents"`.

---

## 5. Changes That Must Wait for RAG/Retrieval Review

These decisions depend on how retrieval is designed. Making them now risks
building metadata that doesn't match the query-time filter patterns.

### 5a. `product` field normalization

Whether `product` should cover process articles (not just product-taxonomy articles)
depends on whether the retrieval layer does product-scoped filtering at all. If
retrieval always passes `knowledge_base` as the primary filter, `product` is
redundant for product articles. If retrieval uses `product` for cross-category
queries ("show me all GSM-related content including processes and pricing"), the
field needs to be extended to cover process articles. Cannot decide until
retrieval patterns are known.

### 5b. Whether `source_type` needs finer granularity

Currently `"article"` or `"attachment"`. The retrieval layer may need to bias
toward XLSX chunks for pricing queries and PDF chunks for policy queries. A more
granular `source_type` (`"text"`, `"pdf"`, `"xlsx"`, `"docx"`, `"pptx"`)
would enable this. But adding it before knowing how Bedrock filter expressions
are structured risks over-engineering.

### 5c. `chunk_index` / `page_number` on chunks

Bedrock handles chunking internally. If chunking is moved to a custom pipeline,
chunk-level metadata (position, page, sheet name) becomes necessary. This
decision depends entirely on whether Bedrock's native chunker is replaced.

### 5d. Freshness / staleness signalling

`updated_at` is present but no retrieval logic currently uses it for recency
ranking or staleness filtering. Whether to add a `days_since_update` computed
field or use `updated_at` directly for recency boosting is a retrieval design
decision, not an ingestion one.

---

## Reference: Current Metadata Schema Per Source Type

### Article text file (`.txt`)
```
article_id            sys_id value (renamed)
article_number        TKT-NNN
title                 short_description value (renamed)
knowledge_base        full path string
main_category         kb segment 1
section               kb segment 2 (absent for flat categories)
sub_category          kb segment 3 (absent for depth <= 1)
source_type           "article"
file_name             generated S3 filename (not original)
file_type             "txt"
content_type          "text/plain"
updated_at            lastUpdate value (renamed)
product               heuristic (absent if None or "")
product_tags          list (absent if not multiproducts)
article_text_hash     sha256 of plain text
word_count            int
```

### Attachment file
```
article_id            sys_id value (renamed)
article_number        TKT-NNN
title                 short_description value (renamed)
knowledge_base        full path string
main_category         kb segment 1
section               kb segment 2 (absent for flat categories)
sub_category          kb segment 3 (absent for depth <= 1)
source_type           "attachment"
file_name             original attachment filename
file_type             extension (pdf, docx, xlsx, pptx, etc.)
content_type          MIME type
updated_at            lastUpdate value (renamed)
product               heuristic (absent if None or "")
product_tags          list (absent if not multiproducts)
attachment_file_hash  sha256 of file bytes
size_bytes            int
converted             "pptx-to-pdf" or "no"
```
