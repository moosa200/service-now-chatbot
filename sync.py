"""
ServiceNow Knowledge Base to S3 Sync Script - FULL-DOC REFACTORED VERSION
=======================================================================

What this script does:
1. Fetches ServiceNow KB articles from JSON API.
2. Saves article text to S3 for Bedrock KB ingestion.
3. Saves attachments to S3 for Bedrock KB ingestion.
4. Saves Bedrock metadata beside each article/attachment.
5. Converts PPTX attachments to PDF for Bedrock compatibility.
6. Creates full-document JSON files under a separate S3 prefix for backend full-doc loading.

Recommended S3 layout:

s3://your-bucket/
  kb-source/
    articles/        -> Bedrock indexes this
    attachments/     -> Bedrock indexes this
  full-docs/         -> Backend loads this only, Bedrock should not index this

Required environment variables:
    SERVICENOW_API_URL
    SERVICENOW_USERNAME
    SERVICENOW_PASSWORD
    S3_BUCKET_NAME

Optional environment variables:
    FULL_DOC_BUCKET_NAME       default: same as S3_BUCKET_NAME
    FULL_DOC_PREFIX            default: full-docs/
    ENABLE_FULL_DOC_EXPORT     default: true
    SYNC_AFTER_DATE
    USE_DYNAMODB
    DYNAMODB_TABLE_NAME
    KNOWLEDGE_BASE_ID
    DATA_SOURCE_ID
    AWS_REGION

Extra packages for full-doc export:
    pip install pymupdf pandas openpyxl tabulate python-docx python-pptx reportlab beautifulsoup4 requests boto3 python-dotenv
"""

import base64
import hashlib
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import boto3
import requests
from bs4 import BeautifulSoup

# ============= LOAD ENVIRONMENT VARIABLES =============
try:
    from dotenv import load_dotenv

    env_path = Path(".") / ".env"
    if env_path.exists():
        load_dotenv(env_path)
        print("✓ Loaded environment variables from .env file\n")
except ImportError:
    pass

# ============= LOGGING SETUP =============
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ============= CONFIGURATION =============
try:
    SERVICENOW_API_URL = os.environ["SERVICENOW_API_URL"]
    SERVICENOW_USERNAME = os.environ["SERVICENOW_USERNAME"]
    SERVICENOW_PASSWORD = os.environ["SERVICENOW_PASSWORD"]
    S3_BUCKET_NAME = os.environ["S3_BUCKET_NAME"]
except KeyError as e:
    logger.error(f"❌ Missing required environment variable: {e}")
    logger.error("\nPlease set environment variables either:")
    logger.error("  1. Create a .env file")
    logger.error("  2. Run your config test script")
    raise SystemExit(1)

SYNC_AFTER_DATE = os.environ.get("SYNC_AFTER_DATE", None)
USE_DYNAMODB = os.environ.get("USE_DYNAMODB", "false").lower() == "true"
DYNAMODB_TABLE_NAME = os.environ.get("DYNAMODB_TABLE_NAME", "servicenow-sync-state")

# Bedrock indexed source prefixes
S3_ARTICLES_PREFIX = "kb-source/articles/"
S3_IMAGES_PREFIX = "images/"
S3_ATTACHMENTS_PREFIX = "kb-source/attachments/"
S3_STATE_KEY = "sync_state/last_successful_sync.json"

# Full-doc export config. Keep this outside Bedrock ingestion prefix.
FULL_DOC_BUCKET_NAME = os.environ.get("FULL_DOC_BUCKET_NAME", S3_BUCKET_NAME)
FULL_DOC_PREFIX = os.environ.get("FULL_DOC_PREFIX", "full-docs/")
ENABLE_FULL_DOC_EXPORT = os.environ.get("ENABLE_FULL_DOC_EXPORT", "true").lower() == "true"

PAGE_SIZE = 50

# Vision model for image description (cheaper than sonnet for bulk OCR fallback)
VISION_MODEL_ID = os.environ.get("VISION_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001")

# AWS Clients
s3_client = boto3.client("s3")
dynamodb_client = boto3.resource("dynamodb") if USE_DYNAMODB else None

# Lazy-initialized — only created if full-doc export actually runs
_textract_client = None
_bedrock_runtime_client = None


def _get_textract_client():
    global _textract_client
    if _textract_client is None:
        _textract_client = boto3.client("textract", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    return _textract_client


def _get_bedrock_runtime_client():
    global _bedrock_runtime_client
    if _bedrock_runtime_client is None:
        _bedrock_runtime_client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))
    return _bedrock_runtime_client


# ============= HELPERS =============

def sanitize_s3_metadata(value: str) -> str:
    """Replace common non-ASCII chars so S3 metadata stays ASCII-safe."""
    if value is None:
        return ""

    replacements = {
        "\u2013": "-",
        "\u2014": "--",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
    }
    for char, replacement in replacements.items():
        value = value.replace(char, replacement)
    return value.encode("ascii", errors="ignore").decode("ascii")


def detect_product(title: str, text: str) -> Optional[str]:
    title_lower = (title or "").lower()

    if any(w in title_lower for w in ["multiproduct", "multi product", "multi-product"]):
        return "multiproducts"
    if "quantica" in title_lower:
        return "quantica"
    if any(w in title_lower for w in ["m2m", "iot"]):
        return "m2m"
    if "b2g" in title_lower:
        return "b2g"
    if any(w in title_lower for w in ["fixed", "ftth", "fiber", "fibre"]):
        return "fixed"
    if "gsm" in title_lower:
        return "gsm"

    return None


def _detect_product_tags(title: str, plain_text: str) -> List[str]:
    """Return display-name product tags found in title+text."""
    combined = f"{title or ''} {plain_text or ''}".lower()
    tag_map = [
        ("GSM", ["gsm"]),
        ("Fixed", ["fixed", "ftth", "fiber", "fibre"]),
        ("M2M", ["m2m", "iot"]),
        ("B2G", ["b2g"]),
        ("Quantica", ["quantica"]),
    ]
    return [name for name, keywords in tag_map if any(kw in combined for kw in keywords)]


def resolve_product(kb_parts: dict, title: str, plain_text: str) -> Tuple[Optional[str], List[str]]:
    """Derive canonical product and optional product tags."""
    sub_category = (kb_parts.get("sub_category") or "").strip()
    section = (kb_parts.get("section") or "").strip()

    if section == "Products" and sub_category:
        sub_lower = sub_category.lower()
        if any(w in sub_lower for w in ["multiproduct", "multi product", "multi-product"]):
            product = "multiproducts"
        elif "gsm" in sub_lower:
            product = "gsm"
        elif any(w in sub_lower for w in ["fixed", "ftth", "fiber", "fibre"]):
            product = "fixed"
        elif any(w in sub_lower for w in ["m2m", "iot"]):
            product = "m2m"
        elif "b2g" in sub_lower:
            product = "b2g"
        elif "quantica" in sub_lower:
            product = "quantica"
        else:
            product = sub_category.lower()
    else:
        title_lower = (title or "").lower()
        multi_kw = ("multiproduct", "multi product", "multi-product")
        combined = f"{title or ''} {plain_text or ''}".lower()

        if any(w in title_lower for w in multi_kw):
            product = "multiproducts"
        elif section == "ServiceNow Lead Management" and any(w in combined for w in multi_kw):
            product = "multiproducts"
        else:
            product = detect_product(title, plain_text)

    product_tags = _detect_product_tags(title, plain_text) if product == "multiproducts" else []
    return product, product_tags


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def get_file_type(filename: str) -> str:
    return Path(filename or "").suffix.lstrip(".").lower() or "bin"


def build_bedrock_metadata(attrs: dict) -> dict:
    return {"metadataAttributes": attrs}


def save_bedrock_metadata_to_s3(source_s3_key: str, attrs: dict) -> None:
    """Upload <source_s3_key>.metadata.json beside the source file in S3."""
    metadata_key = source_s3_key + ".metadata.json"
    clean_attrs = {
        k: v
        for k, v in attrs.items()
        if v is not None
    }

    try:
        s3_client.put_object(
            Bucket=S3_BUCKET_NAME,
            Key=metadata_key,
            Body=json.dumps(build_bedrock_metadata(clean_attrs), indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        logger.debug(f"  Saved Bedrock metadata: {metadata_key}")
    except Exception as e:
        logger.warning(f"  ⚠ Could not save Bedrock metadata {metadata_key}: {e}")


def parse_knowledge_base(knowledge_base: str) -> dict:
    parts = [p.strip() for p in (knowledge_base or "").split(">")]
    non_empty = [p for p in parts if p]
    return {
        "main_category": parts[0] if len(parts) > 0 else "",
        "section": parts[1] if len(parts) > 1 else "",
        "sub_category": parts[2] if len(parts) > 2 else "",
        "kb_domain": non_empty[-1] if non_empty else "",
    }


def convert_pptx_to_pdf(pptx_bytes: bytes, original_filename: str) -> Optional[bytes]:
    """Convert PPTX to simple text-based PDF for Bedrock compatibility."""
    try:
        import tempfile
        from io import BytesIO

        from pptx import Presentation
        from reportlab.lib.pagesizes import landscape, letter
        from reportlab.pdfgen import canvas

        with tempfile.NamedTemporaryFile(suffix=".pptx", delete=False) as tmp_pptx:
            tmp_pptx.write(pptx_bytes)
            tmp_pptx_path = tmp_pptx.name

        prs = Presentation(tmp_pptx_path)
        pdf_buffer = BytesIO()
        c = canvas.Canvas(pdf_buffer, pagesize=landscape(letter))
        width, height = landscape(letter)

        for i, slide in enumerate(prs.slides, 1):
            if i > 1:
                c.showPage()

            c.setFont("Helvetica-Bold", 16)
            c.drawString(50, height - 50, f"Slide {i}")

            y_position = height - 100
            c.setFont("Helvetica", 12)

            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    import textwrap
                    for line in shape.text.strip().split("\n"):
                        for wrapped in textwrap.wrap(line, width=90) or [""]:
                            if y_position < 50:
                                c.showPage()
                                y_position = height - 50
                            c.drawString(50, y_position, wrapped)
                            y_position -= 20

        c.save()
        os.unlink(tmp_pptx_path)

        pdf_bytes = pdf_buffer.getvalue()
        logger.info(f"    ✅ Converted PPTX→PDF ({len(pdf_bytes)} bytes)")
        return pdf_bytes

    except Exception as e:
        logger.warning(f"    ⚠️ PPTX conversion failed for {original_filename}: {e}")
        return None


# ============= FULL-DOC EXPORT =============

def _ocr_page_with_textract(png_bytes: bytes, page_num: int, file_name: str) -> str:
    """Tier 2: Textract OCR for image-only PDF pages."""
    try:
        response = _get_textract_client().detect_document_text(Document={"Bytes": png_bytes})
        lines = [b["Text"] for b in response.get("Blocks", []) if b["BlockType"] == "LINE"]
        text = "\n".join(lines).strip()
        if text:
            logger.info("  Textract OCR page %d of %s (%d chars)", page_num, file_name, len(text))
        return text
    except Exception as e:
        logger.warning("  ⚠ Textract OCR failed page %d of %s: %s", page_num, file_name, e)
        return ""


def _describe_page_with_claude(png_bytes: bytes, page_num: int, file_name: str) -> str:
    """Tier 3: Claude vision description for pages with no extractable text."""
    try:
        import base64 as _base64
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": _base64.b64encode(png_bytes).decode("utf-8"),
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                "Describe what is shown in this image in detail. "
                                "Focus on any data, text, diagrams, charts, processes, "
                                "or information that would be useful in a business knowledge base. "
                                "Be specific and thorough."
                            ),
                        },
                    ],
                }
            ],
        }
        response = _get_bedrock_runtime_client().invoke_model(
            modelId=VISION_MODEL_ID,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        description = json.loads(response["body"].read())["content"][0]["text"].strip()
        logger.info("  Claude vision page %d of %s (%d chars)", page_num, file_name, len(description))
        return description
    except Exception as e:
        logger.warning("  ⚠ Claude vision failed page %d of %s: %s", page_num, file_name, e)
        return ""


def extract_full_doc_pages(file_content: bytes, file_type: str, file_name: str) -> List[Dict]:
    """
    Extract full-document text for backend full-doc loading.
    PDF = page-wise
    Excel = sheet-wise
    CSV/TXT = single page
    DOCX = paragraph/table text
    """
    pages: List[Dict] = []
    file_type = (file_type or "").lower()

    try:
        if file_type == "pdf":
            import fitz

            doc = fitz.open(stream=file_content, filetype="pdf")
            for i, page in enumerate(doc, 1):
                # Tier 1: native text layer — fast and free
                text = page.get_text("text").strip()
                source = "text"

                if not text:
                    # Render page to PNG for OCR / vision
                    png_bytes = page.get_pixmap(dpi=200).tobytes("png")

                    # Tier 2: Textract OCR — catches scanned/printed text
                    text = _ocr_page_with_textract(png_bytes, i, file_name)
                    source = "ocr"

                    if not text:
                        # Tier 3: Claude vision — describes diagrams, charts, photos
                        text = _describe_page_with_claude(png_bytes, i, file_name)
                        source = "vision"

                if text:
                    pages.append({"page_number": i, "type": "page", "text": text, "source": source})
            doc.close()

        elif file_type in ["xlsx", "xls"]:
            import pandas as pd
            from io import BytesIO

            sheets = pd.read_excel(BytesIO(file_content), sheet_name=None)
            for i, (sheet_name, df) in enumerate(sheets.items(), 1):
                df = df.fillna("")
                text = f"Sheet: {sheet_name}\n\n"
                try:
                    text += df.to_markdown(index=False)
                except Exception:
                    text += df.to_string(index=False)

                if text.strip():
                    pages.append({
                        "page_number": i,
                        "type": "sheet",
                        "sheet_name": sheet_name,
                        "text": text,
                    })

        elif file_type == "csv":
            import pandas as pd
            from io import BytesIO

            df = pd.read_csv(BytesIO(file_content)).fillna("")
            try:
                text = df.to_markdown(index=False)
            except Exception:
                text = df.to_string(index=False)

            if text.strip():
                pages.append({"page_number": 1, "type": "csv", "text": text})

        elif file_type == "docx":
            from docx import Document
            from io import BytesIO

            doc = Document(BytesIO(file_content))
            text_parts = []

            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text.strip())

            for table_idx, table in enumerate(doc.tables, 1):
                text_parts.append(f"\nTable {table_idx}:")
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells)
                    if row_text.strip():
                        text_parts.append(row_text)

            text = "\n".join(text_parts).strip()
            if text:
                pages.append({"page_number": 1, "type": "document", "text": text})

        elif file_type == "doc":
            try:
                from docx import Document
                from io import BytesIO

                doc = Document(BytesIO(file_content))
                text_parts = []

                for para in doc.paragraphs:
                    if para.text.strip():
                        text_parts.append(para.text.strip())

                for table_idx, table in enumerate(doc.tables, 1):
                    text_parts.append(f"\nTable {table_idx}:")
                    for row in table.rows:
                        row_text = " | ".join(cell.text.strip() for cell in row.cells)
                        if row_text.strip():
                            text_parts.append(row_text)

                text = "\n".join(text_parts).strip()
                if text:
                    pages.append({"page_number": 1, "type": "document", "text": text})
                else:
                    logger.warning(f"  ⚠ DOC extracted no text (legacy format): {file_name}")
            except Exception:
                logger.warning(f"  ⚠ DOC could not be parsed (legacy .doc requires conversion to .docx): {file_name}")

        elif file_type in ["txt", "text"]:
            text = file_content.decode("utf-8", errors="ignore").strip()
            if text:
                pages.append({"page_number": 1, "type": "text", "text": text})

        else:
            logger.info(f"  Full-doc export skipped: unsupported file type '{file_type}' for {file_name}")

    except Exception as e:
        logger.warning(f"  ⚠ Full-doc extraction failed for {file_name}: {e}")

    return pages


def save_full_doc_json_to_s3(
    article_number: str,
    file_name: str,
    file_hash: str,
    file_content: bytes,
    file_type: str,
    content_type: str,
    metadata: Optional[Dict] = None,
) -> bool:
    """Save extracted full-document text as JSON for backend full-doc loading."""
    if not ENABLE_FULL_DOC_EXPORT:
        logger.info("  Full-doc export disabled")
        return False

    if not FULL_DOC_BUCKET_NAME:
        logger.info("  Full-doc export skipped: FULL_DOC_BUCKET_NAME not configured")
        return False

    pages = extract_full_doc_pages(file_content, file_type, file_name)
    if not pages:
        logger.warning(f"  ⚠ No full-doc text extracted for {file_name}")
        return False

    full_doc = {
        "article_number": article_number,
        "file_name": file_name,
        "attachment_file_hash": file_hash,
        "file_type": file_type,
        "content_type": content_type,
        "page_count": len(pages),
        "exported_at": datetime.now().isoformat(),
        "metadata": metadata or {},
        "pages": pages,
    }

    s3_key = f"{FULL_DOC_PREFIX.rstrip('/')}/{article_number}/{file_hash}.json"

    try:
        s3_client.put_object(
            Bucket=FULL_DOC_BUCKET_NAME,
            Key=s3_key,
            Body=json.dumps(full_doc, ensure_ascii=False, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        logger.info(f"  ✅ Saved full-doc JSON: s3://{FULL_DOC_BUCKET_NAME}/{s3_key}")
        return True

    except Exception as e:
        logger.warning(f"  ⚠ Could not save full-doc JSON for {file_name}: {e}")
        return False


# ============= STATE MANAGEMENT =============

def get_last_sync_timestamp() -> Optional[str]:
    if USE_DYNAMODB:
        return _get_timestamp_from_dynamodb()
    return _get_timestamp_from_s3()


def _get_timestamp_from_s3() -> Optional[str]:
    try:
        response = s3_client.get_object(Bucket=S3_BUCKET_NAME, Key=S3_STATE_KEY)
        state = json.loads(response["Body"].read().decode("utf-8"))
        timestamp = state.get("last_successful_sync")
        logger.info(f"✓ Found last sync timestamp in S3: {timestamp}")
        return timestamp
    except s3_client.exceptions.NoSuchKey:
        logger.info("ℹ No previous sync found in S3 - will perform full sync")
        return None
    except Exception as e:
        logger.warning(f"⚠ Could not read sync state from S3: {e}")
        return None


def _get_timestamp_from_dynamodb() -> Optional[str]:
    try:
        table = dynamodb_client.Table(DYNAMODB_TABLE_NAME)
        response = table.get_item(Key={"sync_id": "latest"})
        if "Item" in response:
            timestamp = response["Item"].get("last_successful_sync")
            logger.info(f"✓ Found last sync timestamp in DynamoDB: {timestamp}")
            return timestamp

        logger.info("ℹ No previous sync found in DynamoDB - will perform full sync")
        return None
    except Exception as e:
        logger.warning(f"⚠ Could not read sync state from DynamoDB: {e}")
        return None


def save_sync_timestamp(timestamp: str, articles_synced: int, high_water_mark: str) -> None:
    if USE_DYNAMODB:
        _save_timestamp_to_dynamodb(timestamp, articles_synced, high_water_mark)
    else:
        _save_timestamp_to_s3(timestamp, articles_synced, high_water_mark)


def _save_timestamp_to_s3(timestamp: str, articles_synced: int, high_water_mark: str) -> None:
    try:
        state = {
            "last_successful_sync": high_water_mark,
            "sync_completed_at": timestamp,
            "articles_synced": articles_synced,
            "sync_type": "incremental" if SYNC_AFTER_DATE or high_water_mark else "full",
        }
        s3_client.put_object(
            Bucket=S3_BUCKET_NAME,
            Key=S3_STATE_KEY,
            Body=json.dumps(state, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        logger.info(f"✓ Saved sync state to S3 (high-water mark: {high_water_mark})")
    except Exception as e:
        logger.error(f"✗ Could not save sync state to S3: {e}")


def _save_timestamp_to_dynamodb(timestamp: str, articles_synced: int, high_water_mark: str) -> None:
    try:
        table = dynamodb_client.Table(DYNAMODB_TABLE_NAME)
        table.put_item(
            Item={
                "sync_id": "latest",
                "last_successful_sync": high_water_mark,
                "sync_completed_at": timestamp,
                "articles_synced": articles_synced,
                "sync_type": "incremental" if SYNC_AFTER_DATE or high_water_mark else "full",
            }
        )
        logger.info(f"✓ Saved sync state to DynamoDB (high-water mark: {high_water_mark})")
    except Exception as e:
        logger.error(f"✗ Could not save sync state to DynamoDB: {e}")


# ============= SERVICENOW API =============

def fetch_kb_articles_batch(
    offset: int = 0,
    limit: int = PAGE_SIZE,
    updated_after: Optional[str] = None,
) -> Optional[Dict]:
    """Fetch a single page of KB articles from the JSON API."""
    try:
        url = f"{SERVICENOW_API_URL}?limit={limit}&offset={offset}"

        if updated_after:
            if "T" in updated_after:
                updated_after = updated_after.replace("T", " ").replace("Z", "")
            url += f"&lastUpdate>{updated_after}"
            logger.info(f"Fetching articles updated after {updated_after} (offset={offset})")
        else:
            logger.info(f"Fetching all articles (limit={limit}, offset={offset})")

        response = requests.get(
            url,
            auth=(SERVICENOW_USERNAME, SERVICENOW_PASSWORD),
            timeout=120,
        )
        response.raise_for_status()

        data = response.json()
        logger.info(f"✓ Parsed JSON: {len(data.get('result', {}).get('articles', []))} articles in this page")
        return data

    except requests.exceptions.RequestException as e:
        logger.error(f"✗ API error: {e}")
        return None


def fetch_all_kb_articles(updated_after: Optional[str] = None) -> List[Dict]:
    """Fetch all KB articles using pagination."""
    all_articles = []
    offset = 0
    total_records = None
    sync_type = "incremental" if updated_after else "full"

    logger.info("=" * 60)
    logger.info(f"Starting {sync_type.upper()} sync")
    logger.info("=" * 60)

    while True:
        api_response = fetch_kb_articles_batch(
            offset=offset,
            limit=PAGE_SIZE,
            updated_after=updated_after,
        )

        if not api_response:
            logger.error("Failed to fetch articles from API")
            break

        result = api_response.get("result", {})
        articles = result.get("articles", [])

        if total_records is None:
            total_records = result.get("total_records", 0)
            logger.info(f"Total records to fetch: {total_records}")

        if not articles:
            break

        all_articles.extend(articles)
        logger.info(f"Progress: fetched {len(all_articles)}/{total_records} articles")

        if len(all_articles) >= total_records:
            break

        offset += PAGE_SIZE

    logger.info("=" * 60)
    logger.info(f"Fetched: {len(all_articles)} articles total")
    logger.info("=" * 60)
    return all_articles


# ============= CONTENT PROCESSING =============

def extract_text_from_html(html_content: str) -> str:
    """Extract plain text from HTML content."""
    if not html_content:
        return ""

    try:
        soup = BeautifulSoup(html_content, "html.parser")
        for element in soup(["script", "style", "iframe", "noscript"]):
            element.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return re.sub(r"\s+", " ", text).strip()
    except Exception as e:
        logger.warning(f"Could not extract text from HTML: {e}")
        return ""


def extract_base64_images(html_content: str, article_number: str) -> List[Dict]:
    """Extract base64 encoded images from HTML."""
    if not html_content:
        return []

    images = []
    base64_pattern = r'src="data:image/(.*?);base64,(.*?)"'
    matches = re.findall(base64_pattern, html_content, re.DOTALL)

    for idx, (image_format, base64_data) in enumerate(matches, 1):
        try:
            image_bytes = base64.b64decode(base64_data)
            file_name = f"embedded_image_{idx}.{image_format}"
            s3_key = f"{S3_IMAGES_PREFIX}{article_number}/{file_name}"
            images.append({
                "file_name": file_name,
                "s3_key": s3_key,
                "image_bytes": image_bytes,
                "format": image_format,
                "size_bytes": len(image_bytes),
            })
        except Exception as e:
            logger.warning(f"Could not decode base64 image {idx}: {e}")

    return images


def save_images_to_s3(images: List[Dict], article_number: str) -> Tuple[List[Dict], int, int]:
    saved_images = []
    success_count = 0
    failure_count = 0

    for image in images:
        try:
            s3_client.put_object(
                Bucket=S3_BUCKET_NAME,
                Key=image["s3_key"],
                Body=image["image_bytes"],
                ContentType=f"image/{image['format']}",
                Metadata={
                    "article-number": article_number,
                    "original-filename": image["file_name"],
                },
            )
            saved_images.append({
                "file_name": image["file_name"],
                "s3_key": image["s3_key"],
                "size_bytes": image["size_bytes"],
            })
            success_count += 1
        except Exception as e:
            logger.error(f"Failed to save image {image['file_name']}: {e}")
            failure_count += 1

    return saved_images, success_count, failure_count


def save_attachment_to_s3(
    article_number: str,
    attachment: Dict,
    article_id: Optional[str] = None,
    title: Optional[str] = None,
    knowledge_base: Optional[str] = None,
    updated_at: Optional[str] = None,
    product: Optional[str] = None,
    kb_parts: Optional[dict] = None,
    product_tags: Optional[List[str]] = None,
) -> Tuple[bool, Optional[Dict]]:
    """
    Save attachment to S3.
    Also uploads Bedrock metadata and full-doc JSON.
    """
    file_name = attachment.get("file_name")
    if not file_name:
        return False, None

    content_type_raw = attachment.get("content_type", "") or ""
    if content_type_raw.startswith("video/"):
        logger.info("  Skipping video attachment: %s (%s)", file_name, content_type_raw)
        return False, None

    try:
        download_url = attachment.get("download_url", "")
        if not download_url:
            logger.warning(f"Attachment {file_name} has no download URL")
            return False, None

        response = requests.get(
            download_url,
            auth=(SERVICENOW_USERNAME, SERVICENOW_PASSWORD),
            timeout=300,
        )
        response.raise_for_status()
        file_content = response.content

        is_pptx = (
            file_name.lower().endswith(".pptx")
            or attachment.get("content_type") == "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        )
        pdf_content = None

        if is_pptx:
            logger.info(f"  🔄 Converting {file_name} to PDF...")
            pdf_content = convert_pptx_to_pdf(file_content, file_name)

            if pdf_content:
                file_content = pdf_content
                file_name = re.sub(r"\.pptx$", ".pdf", file_name, flags=re.IGNORECASE)
                content_type = "application/pdf"
            else:
                logger.warning("  ⚠️ Keeping original PPTX because conversion failed")
                content_type = attachment.get("content_type", "application/octet-stream")
        else:
            content_type = attachment.get("content_type", "application/octet-stream")

        attachment_key = f"{S3_ATTACHMENTS_PREFIX}{article_number}/{file_name}"
        s3_client.put_object(
            Bucket=S3_BUCKET_NAME,
            Key=attachment_key,
            Body=file_content,
            ContentType=content_type,
            Metadata={
                "article-number": article_number,
                "original-filename": sanitize_s3_metadata(file_name),
                "size": str(len(file_content)),
                "converted": "pptx-to-pdf" if is_pptx and pdf_content else "no",
            },
        )

        att_hash = hash_bytes(file_content)
        file_type = get_file_type(file_name)
        _kb = kb_parts if kb_parts is not None else parse_knowledge_base(knowledge_base)

        common_metadata = {
            "kb_domain": _kb["kb_domain"],
            "main_category": _kb["main_category"],
            "section": _kb["section"],
            "sub_category": _kb["sub_category"],
            "product": product or "",
            "source_type": "attachment",
            "article_number": article_number,
            "attachment_file_hash": att_hash,
            "file_name": file_name,
            "lastUpdate": updated_at or "",
        }

        # Full-doc JSON for backend full-document loading.
        save_full_doc_json_to_s3(
            article_number=article_number,
            file_name=file_name,
            file_hash=att_hash,
            file_content=file_content,
            file_type=file_type,
            content_type=content_type,
            metadata=common_metadata,
        )

        # Bedrock metadata for filtering.
        save_bedrock_metadata_to_s3(attachment_key, common_metadata)

        logger.debug(f"✓ Saved attachment: {file_name} ({len(file_content)} bytes)")
        return True, {
            "file_name": file_name,
            "s3_key": attachment_key,
            "content_type": content_type,
            "size_bytes": len(file_content),
            "attachment_file_hash": att_hash,
            "converted": "pptx-to-pdf" if is_pptx and pdf_content else "no",
        }

    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        logger.error(f"Failed to save attachment {file_name}: HTTP {status} {e}")
        return False, None
    except Exception as e:
        logger.error(f"Failed to save attachment {file_name}: {e}")
        return False, None


# ============= ARTICLE PROCESSING =============

def process_article(article: Dict) -> Tuple[bool, Optional[str], int, int]:
    """Process a single article: extract content, save to S3."""
    article_number = article.get("number")
    if not article_number:
        logger.error("Article has no number, skipping")
        return False, None, 0, 0

    try:
        html_content = article.get("text", "")
        plain_text = extract_text_from_html(html_content)
        attachments = article.get("attachments") or []

        if not plain_text.strip() and not attachments:
            logger.info("  Skipping empty article (no text, no attachments): %s", article_number)
            return True, article.get("lastUpdate") or article.get("sys_updated_on", ""), 0, 0

        title = article.get("short_description", "") or article.get("title", "")
        article_id = article.get("sys_id")
        knowledge_base = article.get("knowledge_base")
        updated_at = article.get("lastUpdate") or article.get("sys_updated_on", "")
        kb_parts = parse_knowledge_base(knowledge_base)
        product, product_tags = resolve_product(kb_parts, title, plain_text)

        if product:
            logger.info(f"  Tagged {article_number} as product={product}")

        images = extract_base64_images(html_content, article_number)
        saved_images, images_saved, images_failed = save_images_to_s3(images, article_number)
        saved_attachments = []
        attachments_saved = 0
        attachments_failed = 0

        for attachment in attachments:
            success, att_metadata = save_attachment_to_s3(
                article_number,
                attachment,
                article_id=article_id,
                title=title,
                knowledge_base=knowledge_base,
                updated_at=updated_at,
                product=product,
                kb_parts=kb_parts,
                product_tags=product_tags,
            )
            if success:
                saved_attachments.append(att_metadata)
                attachments_saved += 1
            else:
                attachments_failed += 1

        total_saved = images_saved + attachments_saved
        total_failed = images_failed + attachments_failed

        if title:
            safe_title = re.sub(r"[^\w\s-]", "", title)
            safe_title = safe_title.replace(" ", "_")
            safe_title = safe_title[:80].strip("_")
            filename = f"{article_number}_{safe_title}.txt"
        else:
            filename = f"{article_number}.txt"

        text_key = f"{S3_ARTICLES_PREFIX}{filename}"
        article_text_hash = hash_text(plain_text)

        if plain_text.strip():
            s3_client.put_object(
                Bucket=S3_BUCKET_NAME,
                Key=text_key,
                Body=plain_text.encode("utf-8"),
                ContentType="text/plain",
                Metadata={
                    "article-number": article_number,
                    "short-description": sanitize_s3_metadata((title or "No title")[:1000]),
                    "last-update": updated_at,
                },
            )

            save_bedrock_metadata_to_s3(text_key, {
                "kb_domain": kb_parts["kb_domain"],
                "main_category": kb_parts["main_category"],
                "section": kb_parts["section"],
                "sub_category": kb_parts["sub_category"],
                "product": product or "",
                "source_type": "article",
                "article_number": article_number,
                "file_name": filename,
                "lastUpdate": updated_at or "",
            })

        files_info = f"{len(saved_images)} imgs, {len(saved_attachments)} attachments"
        logger.info(f"✓ {article_number} - {(title or 'No title')[:50]} ({files_info})")

        return True, updated_at, total_saved, total_failed

    except Exception as e:
        logger.error(f"✗ Failed to process {article_number}: {e}")
        import traceback

        traceback.print_exc()
        return False, None, 0, 0


# ============= MAIN SYNC LOGIC =============

def sync_articles() -> Dict:
    """Main sync function for full and incremental sync."""
    sync_start = datetime.now()

    logger.info("=" * 60)
    logger.info("ServiceNow KB to S3 Sync - FULL-DOC REFACTORED VERSION")
    logger.info(f"Mode: {'DynamoDB' if USE_DYNAMODB else 'S3'} state tracking")
    logger.info(f"Started: {sync_start.isoformat()}")
    logger.info(f"Bedrock source prefix: {S3_ARTICLES_PREFIX}, {S3_ATTACHMENTS_PREFIX}")
    logger.info(f"Full-doc export: {'enabled' if ENABLE_FULL_DOC_EXPORT else 'disabled'}")
    logger.info(f"Full-doc location: s3://{FULL_DOC_BUCKET_NAME}/{FULL_DOC_PREFIX}")
    logger.info("=" * 60)

    summary = {
        "sync_started": sync_start.isoformat(),
        "sync_type": None,
        "total_articles": 0,
        "articles_succeeded": 0,
        "articles_failed": 0,
        "files_saved": 0,
        "files_failed": 0,
        "high_water_mark": None,
        "errors": [],
    }

    if SYNC_AFTER_DATE:
        sync_after = SYNC_AFTER_DATE
        summary["sync_type"] = "manual_incremental"
        logger.info(f"📅 Manual override: Syncing articles after {sync_after}")
    else:
        sync_after = get_last_sync_timestamp()
        summary["sync_type"] = "incremental" if sync_after else "full"

    articles = fetch_all_kb_articles(updated_after=sync_after)

    if not articles:
        logger.info("✓ No articles to sync")
        summary["total_articles"] = 0
        summary["high_water_mark"] = sync_after or "1970-01-01 00:00:00"
        sync_end = datetime.now()
        summary["sync_completed"] = sync_end.isoformat()
        summary["duration"] = str(sync_end - sync_start)
        summary["status"] = "success"
        if sync_after:
            save_sync_timestamp(timestamp=sync_after, articles_synced=0, high_water_mark=sync_after)
        print_summary(summary)
        return summary

    summary["total_articles"] = len(articles)
    high_water_mark = sync_after or "1970-01-01 00:00:00"

    logger.info(f"\nProcessing {len(articles)} articles...")
    logger.info("=" * 60)

    for i, article in enumerate(articles, 1):
        article_number = article.get("number", "UNKNOWN")
        if i % 10 == 0:
            logger.info(f"Progress: {i}/{len(articles)} articles processed")

        success, updated_at, files_saved, files_failed = process_article(article)

        if success:
            summary["articles_succeeded"] += 1
            summary["files_saved"] += files_saved
            summary["files_failed"] += files_failed
            if updated_at and updated_at > high_water_mark:
                high_water_mark = updated_at
        else:
            summary["articles_failed"] += 1
            summary["errors"].append(f"Failed: {article_number}")

    summary["high_water_mark"] = high_water_mark
    sync_end = datetime.now()

    save_sync_timestamp(
        timestamp=high_water_mark,
        articles_synced=summary["articles_succeeded"],
        high_water_mark=high_water_mark,
    )

    summary["sync_completed"] = sync_end.isoformat()
    summary["duration"] = str(sync_end - sync_start)
    summary["status"] = "success" if summary["articles_failed"] == 0 else "partial_success"

    print_summary(summary)

    if summary["articles_succeeded"] > 0:
        try:
            logger.info("\n🔄 Triggering Bedrock Knowledge Base sync...")
            bedrock_client = boto3.client(
                "bedrock-agent",
                region_name=os.environ.get("AWS_REGION", "us-east-1"),
            )
            kb_id = os.environ.get("KNOWLEDGE_BASE_ID")
            ds_id = os.environ.get("DATA_SOURCE_ID")

            if kb_id and ds_id:
                response = bedrock_client.start_ingestion_job(
                    knowledgeBaseId=kb_id,
                    dataSourceId=ds_id,
                )
                job_id = response["ingestionJob"]["ingestionJobId"]
                logger.info(f"✅ Bedrock sync started: job {job_id}")
                summary["bedrock_sync_job_id"] = job_id
            else:
                logger.warning("⚠️ KNOWLEDGE_BASE_ID or DATA_SOURCE_ID not set, skipping Bedrock sync")
        except Exception as e:
            logger.error(f"❌ Failed to trigger Bedrock sync: {e}")

    return summary


def print_summary(summary: Dict) -> None:
    logger.info("")
    logger.info("=" * 60)
    logger.info("SYNC SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Type:                 {summary['sync_type'].upper()}")
    logger.info(f"Started:              {summary['sync_started']}")
    logger.info(f"Completed:            {summary.get('sync_completed', 'N/A')}")
    logger.info(f"Duration:             {summary.get('duration', 'N/A')}")
    logger.info("")
    logger.info("Articles:")
    logger.info(f"  Total:              {summary['total_articles']}")
    logger.info(f"  Succeeded:          {summary['articles_succeeded']} ✓")
    logger.info(f"  Failed:             {summary['articles_failed']} ✗")
    logger.info("")
    logger.info("Files (Images + Attachments):")
    logger.info(f"  Saved:              {summary['files_saved']} ✓")
    logger.info(f"  Failed:             {summary['files_failed']} ✗")
    logger.info("")
    logger.info(f"High-Water Mark:      {summary['high_water_mark']}")
    logger.info(f"Status:               {summary.get('status', 'unknown').upper()}")

    if summary["errors"]:
        logger.info("")
        logger.info("Errors:")
        for error in summary["errors"][:10]:
            logger.info(f"  • {error}")
        if len(summary["errors"]) > 10:
            logger.info(f"  ... and {len(summary['errors']) - 10} more")

    logger.info("=" * 60)
    if summary["articles_succeeded"] > 0:
        logger.info("")
        logger.info("✅ Sync complete!")
        logger.info("")
        logger.info("Next steps:")
        logger.info("  1. Wait for Bedrock KB sync to complete")
        logger.info("  2. Verify full-doc JSON files exist under full-docs/")
        logger.info("  3. Test queries with updated backend full-doc loading")
        logger.info(f"\nS3 Bucket: s3://{S3_BUCKET_NAME}/")


# ============= LAMBDA HANDLER =============

def lambda_handler(event, context):
    logger.info("=" * 60)
    logger.info("Lambda Sync Triggered")
    logger.info(f"Function: {context.function_name if context else 'local'}")
    logger.info(f"Request ID: {context.aws_request_id if context else 'N/A'}")
    logger.info("=" * 60)

    try:
        summary = sync_articles()
        return {
            "statusCode": 200,
            "body": json.dumps({"message": "Sync completed successfully", "summary": summary}),
        }
    except Exception as e:
        logger.error(f"✗ Sync failed: {e}")
        import traceback

        traceback.print_exc()
        return {
            "statusCode": 500,
            "body": json.dumps({"message": "Sync failed", "error": str(e)}),
        }


# ============= MAIN EXECUTION =============

if __name__ == "__main__":
    try:
        sync_articles()
    except KeyboardInterrupt:
        logger.info("\n\n⚠ Sync interrupted by user")
    except Exception as e:
        logger.error(f"\n✗ Unexpected error: {e}")
        import traceback

        traceback.print_exc()
