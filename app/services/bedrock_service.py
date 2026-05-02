import asyncio
import json
import logging
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import boto3
from botocore.config import Config

from utils.config import settings


boto_config = Config(read_timeout=120)
logger = logging.getLogger(__name__)


# =============================================================================
# METADATA FIELD NAMES
# =============================================================================
# Metadata fields written by sync.py and used here for retrieval filters:
# kb_domain, main_category, section, sub_category,
# product, source_type, article_number,
# attachment_file_hash, file_name, lastUpdate
# =============================================================================

ALLOWED_METADATA = {
    "product": [
        "gsm",
        "cloud",
        "fixed",
        "m2m",
        "quantica",
        "b2g",
        "multiproducts",
    ],
    "section": [
        "Products",
        "Billing",
        "Onboarding Processes",
        "ServiceNow Lead Management",
        "Contract Management",
        "Credit Evaluation",
        "Number Management",
        "Devices",
        "Roaming",
        "Post Sales, CX and Escalation handling",
        "Change Management",
        "DBSS Manuals",
        "A2P Messaging Policy",
        "CMET",
        "Other",
    ],
    "source_type": [
        "article",
        "attachment",
    ],
    "main_category": [
        "Process Repository",
        "Supporting Documents",
        "Portal Links",
    ],
    "kb_domain": [
        "GSM",
        "Cloud",
        "M2M/IoT",
        "Fixed",
        "Quantica",
        "Billing",
        "Onboarding Processes",
        "ServiceNow Lead Management",
        "Post Sales, CX and Escalation handling",
        "Devices",
        "Number Management",
        "Credit Evaluation",
        "Roaming",
        "Contract Management",
        "CMET",
        "DBSS Manuals",
        "A2P Messaging Policy",
        "Change Management",
        "Other",
        "Supporting Documents",
        "Portal Links",
    ],
}

REAL_PRODUCT_FAMILIES = {"gsm", "cloud", "fixed", "m2m", "quantica"}

_PRODUCT_TO_KB_DOMAIN = {
    "gsm": "GSM",
    "cloud": "Cloud",
    "fixed": "Fixed",
    "m2m": "M2M/IoT",
    "quantica": "Quantica",
}

DEFAULT_FULL_DOC_PREFIX = "full-docs/"
MAX_FULL_DOC_CHARS = 180_000
MAX_MULTI_DOCS_TO_EXPAND = 5
MAX_RETRIEVAL_RESULTS = 30
MIN_RETRIEVAL_RESULTS = 5


# =============================================================================
# DOMAIN NORMALIZATION
# =============================================================================

TYPO_ALIASES = {
    "pacakges": "packages",
    "pakages": "packages",
    "packges": "packages",
    "packeges": "packages",
    "bolton": "boltons",
    "bolt on": "boltons",
    "bolt ons": "boltons",
    "bundel": "bundle",
    "bundels": "bundles",
    "tats": "tat",
    "turn around": "turnaround",
    "service now": "servicenow",
    "servicenow": "servicenow",
    "multi product": "multiproduct",
    "multi-product": "multiproduct",
    "multiproducts": "multiproduct",
}

PRODUCT_ALIASES = {
    "gsm": ["gsm", "mobile communication", "mobile communications"],
    "cloud": ["cloud", "garaj", "m365", "office 365", "cloud box", "jazz cloud"],
    "fixed": ["fixed", "ftth", "uan", "sip", "mmr", "fiber", "fibre"],
    "m2m": ["m2m", "iot", "m2m/iot", "raabta", "tracker"],
    "quantica": ["quantica", "cpaas", "boost", "awaaz", "vrbt"],
}

PACKAGE_TERMS = {
    "package",
    "packages",
    "bundle",
    "bundles",
    "bolton",
    "boltons",
    "base plan",
    "base plans",
    "plans",
    "rates",
    "pricing",
    "price",
}

TAT_TERMS = {
    "tat",
    "turnaround",
    "timeline",
    "sla",
    "sla/tat",
    "duration",
    "time line",
}

PROCESS_TERMS = {
    "how to",
    "steps",
    "process",
    "procedure",
    "workflow",
    "manual",
    "sop",
    "guide",
    "onboarding",
    "activation",
    "creation",
    "create",
    "submit",
    "lock",
    "lead",
    "opportunity",
}

SUPPORTING_DOC_TERMS = {
    "form",
    "template",
    "agreement",
    "annexure",
    "annex",
    "order form",
    "sof",
    "msa",
    "sla terms",
    "contract extension",
}

PORTAL_TERMS = {"portal", "link", "url"}


@dataclass
class RetrievalAttempt:
    name: str
    query: str
    num_results: int
    metadata_filter: Optional[Dict[str, Any]] = None


# =============================================================================
# BASIC HELPERS
# =============================================================================

_INAPPROPRIATE_PATTERNS = re.compile(
    r"\b(fuck|shit|bitch|cunt|dick|cock|pussy|sex|porn|nude|naked|boobs|tits|nipple|masturbat|orgasm|erection)\b",
    re.IGNORECASE,
)


def is_conversational(question: str) -> bool:
    q = re.sub(r"[^a-z0-9\s]", "", question.lower().strip())
    q = re.sub(r"\s+", " ", q).strip()
    q = re.sub(r"\br\b", "are", q)
    q = re.sub(r"\bu\b", "you", q)
    return q in {
        "hi",
        "hello",
        "hey",
        "how are you",
        "good morning",
        "good afternoon",
        "good evening",
        "who are you",
        "what are you",
        "what can you do",
        "help",
        "thanks",
        "thank you",
        "ok",
        "okay",
    }


def is_inappropriate(question: str) -> bool:
    return bool(_INAPPROPRIATE_PATTERNS.search(question))


def normalize_query(query: str) -> str:
    q = (query or "").strip().lower()
    q = re.sub(r"\s+", " ", q)

    for wrong, correct in sorted(TYPO_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        q = re.sub(rf"\b{re.escape(wrong)}\b", correct, q)

    q = re.sub(r"\s+", " ", q).strip()
    return q


def extract_article_number(uri: str) -> Optional[str]:
    match = re.search(r"TKT-\d+", uri or "")
    return match.group(0) if match else None


def _safe_json_loads(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    return None


def _equals_filter(key: str, value: str) -> Dict[str, Any]:
    return {"equals": {"key": key, "value": value}}


def _and_filter(filters: List[Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    filters = [f for f in filters if f]
    if not filters:
        return None
    if len(filters) == 1:
        return filters[0]
    return {"andAll": filters}


def _contains_any(q: str, terms: set[str]) -> bool:
    return any(term in q for term in terms)


def detect_product_family(q: str) -> Optional[str]:
    for product, aliases in PRODUCT_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", q):
                return product
    return None


def detect_topic_tags(q: str) -> List[str]:
    tags = []

    if "multiproduct" in q:
        tags.append("multiproduct")
    if "servicenow" in q or "lead management" in q or "opportunity" in q:
        tags.append("servicenow")
    if _contains_any(q, PACKAGE_TERMS):
        tags.append("packages")
    if _contains_any(q, TAT_TERMS):
        tags.append("tat")
    if _contains_any(q, SUPPORTING_DOC_TERMS):
        tags.append("supporting_document")
    if _contains_any(q, PORTAL_TERMS):
        tags.append("portal_link")

    return sorted(set(tags))



# =============================================================================
# BEDROCK SERVICE
# =============================================================================

class BedrockService:
    def __init__(self):
        logger.info("Initializing BedrockService")

        session_kwargs = {"region_name": settings.AWS_REGION}

        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            logger.info("Using AWS credentials from environment/settings")
            session_kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY_ID
            session_kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY
        else:
            logger.info("Using default AWS credential chain / IAM role")

        self.bedrock_agent_runtime = boto3.client(
            "bedrock-agent-runtime",
            config=boto_config,
            **session_kwargs,
        )

        self.bedrock_runtime = boto3.client(
            "bedrock-runtime",
            config=boto_config,
            **session_kwargs,
        )

        self.bedrock_agent = boto3.client(
            "bedrock-agent",
            config=boto_config,
            **session_kwargs,
        )

        self.s3_client = boto3.client("s3", **session_kwargs)
        self._validate_config()

        logger.info(
            "BedrockService initialized | region=%s | kb_id=%s | model=%s",
            settings.AWS_REGION,
            settings.KNOWLEDGE_BASE_ID,
            settings.BEDROCK_MODEL_ARN,
        )

    # -------------------------------------------------------------------------
    # Config
    # -------------------------------------------------------------------------
    def _validate_config(self) -> None:
        if not settings.KNOWLEDGE_BASE_ID:
            raise ValueError("KNOWLEDGE_BASE_ID not configured")

        if not settings.BEDROCK_MODEL_ARN:
            raise ValueError("BEDROCK_MODEL_ARN not configured")

    def _get_classifier_model_id(self) -> str:
        return getattr(settings, "BEDROCK_CLASSIFIER_MODEL_ARN", settings.BEDROCK_MODEL_ARN)

    def _get_full_doc_bucket(self) -> str:
        return getattr(settings, "FULL_DOC_BUCKET_NAME", None) or getattr(settings, "S3_BUCKET_NAME", "")

    def _get_full_doc_prefix(self) -> str:
        return getattr(settings, "FULL_DOC_PREFIX", DEFAULT_FULL_DOC_PREFIX)

    # -------------------------------------------------------------------------
    # Rule Router
    # -------------------------------------------------------------------------
    def _rule_route(self, normalized_question: str) -> Dict[str, Any]:
        q = normalized_question
        product_family = detect_product_family(q)
        topic_tags = detect_topic_tags(q)

        answer_scope = "focused"
        requires_document_expansion = False
        retrieval_strategy = "standard"
        main_category = None
        section = None
        kb_domain = None
        source_type = None
        rule_confidence = 0.55

        if _contains_any(q, PORTAL_TERMS):
            answer_scope = "brief"
            retrieval_strategy = "portal_lookup"
            main_category = "Portal Links"
            kb_domain = "Portal Links"
            requires_document_expansion = False
            rule_confidence = 0.90

        elif _contains_any(q, SUPPORTING_DOC_TERMS):
            answer_scope = "focused"
            retrieval_strategy = "supporting_document_lookup"
            main_category = "Supporting Documents"
            kb_domain = "Supporting Documents"
            source_type = "attachment"
            requires_document_expansion = False
            rule_confidence = 0.88

        elif _contains_any(q, TAT_TERMS):
            answer_scope = "comprehensive"
            retrieval_strategy = "multi_document"
            main_category = "Process Repository"
            kb_domain = _PRODUCT_TO_KB_DOMAIN.get(product_family) if product_family else None
            requires_document_expansion = True
            rule_confidence = 0.90

        elif _contains_any(q, PACKAGE_TERMS):
            answer_scope = "comprehensive"
            retrieval_strategy = "multi_document"
            main_category = "Process Repository"
            kb_domain = _PRODUCT_TO_KB_DOMAIN.get(product_family) if product_family else None
            requires_document_expansion = True
            rule_confidence = 0.88

        elif _contains_any(q, PROCESS_TERMS):
            answer_scope = "comprehensive"
            retrieval_strategy = "single_document"
            main_category = "Process Repository"
            kb_domain = _PRODUCT_TO_KB_DOMAIN.get(product_family) if product_family else None
            requires_document_expansion = True
            rule_confidence = 0.82

        elif product_family and q.strip() in {product_family, *PRODUCT_ALIASES.get(product_family, [])}:
            answer_scope = "overview"
            retrieval_strategy = "overview"
            main_category = "Process Repository"
            kb_domain = _PRODUCT_TO_KB_DOMAIN.get(product_family)
            requires_document_expansion = False
            rule_confidence = 0.80

        if "multiproduct" in q:
            answer_scope = "comprehensive"
            retrieval_strategy = "single_document"
            main_category = "Process Repository"
            kb_domain = "ServiceNow Lead Management"
            section = "ServiceNow Lead Management"
            requires_document_expansion = True
            topic_tags = sorted(set(topic_tags + ["multiproduct", "servicenow"]))
            rule_confidence = 0.90

        return {
            "product": product_family,
            "product_family": product_family,
            "section": section,
            "kb_domain": kb_domain,
            "source_type": source_type,
            "main_category": main_category,
            "topic_tags": topic_tags,
            "retrieval_query": q,
            "suggested_num_results": 20 if retrieval_strategy == "multi_document" else 12,
            "answer_scope": answer_scope,
            "requires_document_expansion": requires_document_expansion,
            "retrieval_strategy": retrieval_strategy,
            "confidence": rule_confidence,
            "reason": "Rule router result",
        }

    # -------------------------------------------------------------------------
    # LLM Classifier
    # -------------------------------------------------------------------------
    def _build_classifier_prompt(self, question: str, rule_route: Dict[str, Any]) -> str:
        return f"""
You are a query router for Jazz ProcessHub, a Bedrock Knowledge Base containing Jazz Business process articles and attachments.

Return ONLY valid JSON. Do not output markdown.

Use the rule router as a hint, but correct it if clearly wrong.

Important business defaults:
- "gsm packages", "gsm bundles", "gsm boltons", "gsm base plans" mean complete product/package list.
- "quantica tats", "cloud tats", "billing tat", "device tat" mean complete TAT lookup.
- "how to", "process", "workflow", "manual", "SOP", "steps" mean full procedure/manual answer.
- "portal", "link", "url" means portal lookup.
- "form", "template", "agreement", "annexure", "order form", "SOF" means supporting document lookup.
- "multiproduct" is a ServiceNow workflow/topic, not a real product family.

Allowed metadata values currently indexed:
product: {json.dumps(ALLOWED_METADATA["product"])}
section: {json.dumps(ALLOWED_METADATA["section"])}
source_type: {json.dumps(ALLOWED_METADATA["source_type"])}
main_category: {json.dumps(ALLOWED_METADATA["main_category"])}
kb_domain: {json.dumps(ALLOWED_METADATA["kb_domain"])}

kb_domain is the most reliable filter field. It is the rightmost leaf segment of the knowledge_base path.
Use kb_domain instead of section for domain-level filtering whenever possible.

Answer scopes:
- brief
- overview
- focused
- comprehensive

Retrieval strategies:
- overview
- standard
- single_document
- multi_document
- portal_lookup
- supporting_document_lookup

Return this exact JSON:
{{
  "product": null,
  "product_family": null,
  "section": null,
  "kb_domain": null,
  "source_type": null,
  "main_category": null,
  "topic_tags": [],
  "retrieval_query": "",
  "suggested_num_results": 10,
  "answer_scope": "focused",
  "requires_document_expansion": false,
  "retrieval_strategy": "standard",
  "confidence": 0.0,
  "reason": "short reason, no hidden chain of thought"
}}

Rule router hint:
{json.dumps(rule_route, ensure_ascii=False, indent=2)}

User question:
{question}
"""

    async def classify_query_metadata(self, question: str) -> Dict[str, Any]:
        start_time = datetime.utcnow()
        normalized_question = normalize_query(question)
        rule_route = self._rule_route(normalized_question)

        logger.info("=" * 80)
        logger.info("QUERY CLASSIFICATION STARTED")
        logger.info("Original question: %s", question)
        logger.info("Normalized question: %s", normalized_question)
        logger.info("Rule route: %s", json.dumps(rule_route, ensure_ascii=False))

        prompt = self._build_classifier_prompt(normalized_question, rule_route)

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 700,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }

        try:
            response = await asyncio.to_thread(
                self.bedrock_runtime.invoke_model,
                modelId=self._get_classifier_model_id(),
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )

            response_body = json.loads(response["body"].read())
            raw_text = response_body["content"][0]["text"].strip()
            llm_route = _safe_json_loads(raw_text)

            if not llm_route:
                logger.warning("Classifier invalid JSON. Falling back to rule route | raw=%s", raw_text)
                final_route = rule_route
            else:
                llm_route = self._sanitize_classification(llm_route, normalized_question)
                final_route = self._merge_rule_and_llm_routes(rule_route, llm_route)

        except Exception as e:
            logger.error("LLM classification failed. Falling back to rule route: %s", e, exc_info=True)
            final_route = rule_route

        total_ms = (datetime.utcnow() - start_time).total_seconds() * 1000
        logger.info("Final classification: %s", json.dumps(final_route, ensure_ascii=False))
        logger.info("QUERY CLASSIFICATION COMPLETED | total_ms=%s", round(total_ms, 2))
        logger.info("=" * 80)

        return final_route

    def _sanitize_classification(self, route: Dict[str, Any], original_question: str) -> Dict[str, Any]:
        cleaned: Dict[str, Any] = {}

        for key in ["product", "section", "source_type", "main_category", "kb_domain"]:
            value = route.get(key)
            if isinstance(value, str):
                value = value.strip()
            cleaned[key] = value if value in ALLOWED_METADATA[key] else None

        # Never hard-filter by source_type — correct answer may be in article text or attachment.
        cleaned["source_type"] = None

        product_family = route.get("product_family") or cleaned.get("product")
        if isinstance(product_family, str):
            product_family = product_family.strip().lower()
        cleaned["product_family"] = product_family if product_family in REAL_PRODUCT_FAMILIES else None

        topic_tags = route.get("topic_tags") or []
        if not isinstance(topic_tags, list):
            topic_tags = []
        cleaned["topic_tags"] = sorted(set(str(t).strip().lower() for t in topic_tags if str(t).strip()))

        retrieval_query = route.get("retrieval_query")
        if not isinstance(retrieval_query, str) or not retrieval_query.strip():
            retrieval_query = original_question
        cleaned["retrieval_query"] = retrieval_query.strip()

        suggested_num_results = route.get("suggested_num_results", 10)
        try:
            suggested_num_results = int(suggested_num_results)
        except (TypeError, ValueError):
            suggested_num_results = 10
        cleaned["suggested_num_results"] = max(MIN_RETRIEVAL_RESULTS, min(suggested_num_results, MAX_RETRIEVAL_RESULTS))

        answer_scope = route.get("answer_scope", "focused")
        if answer_scope not in {"brief", "focused", "comprehensive", "overview"}:
            answer_scope = "focused"
        cleaned["answer_scope"] = answer_scope

        strategy = route.get("retrieval_strategy", "standard")
        if strategy not in {
            "overview",
            "standard",
            "single_document",
            "multi_document",
            "portal_lookup",
            "supporting_document_lookup",
        }:
            strategy = "standard"
        cleaned["retrieval_strategy"] = strategy

        requires_document_expansion = route.get("requires_document_expansion", False)
        cleaned["requires_document_expansion"] = bool(requires_document_expansion)

        if cleaned["answer_scope"] == "overview":
            cleaned["requires_document_expansion"] = False

        confidence = route.get("confidence", 0)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0
        cleaned["confidence"] = max(0, min(confidence, 1))

        reason = route.get("reason", "")
        cleaned["reason"] = reason if isinstance(reason, str) else ""

        return cleaned

    def _merge_rule_and_llm_routes(self, rule_route: Dict[str, Any], llm_route: Dict[str, Any]) -> Dict[str, Any]:
        final = {**llm_route}

        rule_scope = rule_route.get("answer_scope")
        rule_strategy = rule_route.get("retrieval_strategy")
        rule_conf = float(rule_route.get("confidence", 0) or 0)
        llm_conf = float(llm_route.get("confidence", 0) or 0)

        protected_strategies = {
            "multi_document",
            "single_document",
            "portal_lookup",
            "supporting_document_lookup",
        }

        # Protect deterministic business routes like gsm packages, quantica tat, multiproduct.
        if rule_strategy in protected_strategies and rule_conf >= 0.82:
            final["answer_scope"] = rule_scope
            final["retrieval_strategy"] = rule_strategy
            final["requires_document_expansion"] = rule_route.get("requires_document_expansion", False)
            final["reason"] = f"Rule-protected route applied. LLM reason: {llm_route.get('reason', '')}"

        for key in ["product", "product_family", "section", "kb_domain", "main_category"]:
            if not final.get(key) and rule_route.get(key):
                final[key] = rule_route[key]

        topic_tags = sorted(set((final.get("topic_tags") or []) + (rule_route.get("topic_tags") or [])))
        final["topic_tags"] = topic_tags

        final["retrieval_query"] = (
            final.get("retrieval_query")
            or rule_route.get("retrieval_query")
            or ""
        ).strip()

        # Never allow source_type to become a hard retrieval route/filter.
        # The correct answer may be in article text or an attachment/manual.
        final["source_type"] = None

        final["confidence"] = max(rule_conf, llm_conf)
        return final

    # -------------------------------------------------------------------------
    # Retrieval attempts
    # -------------------------------------------------------------------------
    def _build_retrieval_config(
        self,
        num_results: int,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        config = {
            "vectorSearchConfiguration": {
                "numberOfResults": num_results,
            }
        }

        if metadata_filter:
            config["vectorSearchConfiguration"]["filter"] = metadata_filter

        return config

    def _build_retrieval_attempts(
        self,
        classification: Dict[str, Any],
        normalized_question: str,
        requested_num_results: int,
    ) -> List[RetrievalAttempt]:
        query = classification.get("retrieval_query") or normalized_question
        query = normalize_query(query)

        strategy = classification.get("retrieval_strategy", "standard")
        product = classification.get("product") or classification.get("product_family")
        section = classification.get("section")
        kb_domain = classification.get("kb_domain")
        main_category = classification.get("main_category")

        suggested = classification.get("suggested_num_results", requested_num_results)
        try:
            suggested = int(suggested)
        except (TypeError, ValueError):
            suggested = requested_num_results

        broad_n = max(requested_num_results, suggested)
        broad_n = max(MIN_RETRIEVAL_RESULTS, min(broad_n, MAX_RETRIEVAL_RESULTS))
        # Supplementary filtered attempts are smaller — they add to the no-filter pool,
        # not replace it.
        supp_n = max(MIN_RETRIEVAL_RESULTS, min(max(12, suggested // 2), MAX_RETRIEVAL_RESULTS))

        attempts: List[RetrievalAttempt] = []

        # No-filter broad always runs first and is the primary candidate source.
        # Metadata-filtered attempts are supplementary — they contribute additional
        # candidates that receive a small metadata bonus during scoring but never
        # replace the broad pool.
        attempts.append(RetrievalAttempt("no_filter_broad", query, broad_n, None))

        if strategy == "portal_lookup":
            attempts.append(
                RetrievalAttempt(
                    name="portal_filter",
                    query=query,
                    num_results=supp_n,
                    metadata_filter=_equals_filter("main_category", "Portal Links"),
                )
            )

        elif strategy == "supporting_document_lookup":
            attempts.append(
                RetrievalAttempt(
                    name="supporting_docs_filter",
                    query=query,
                    num_results=supp_n,
                    metadata_filter=_equals_filter("main_category", "Supporting Documents"),
                )
            )
            attempts.append(
                RetrievalAttempt(
                    name="supporting_docs_attachments",
                    query=query,
                    num_results=supp_n,
                    metadata_filter=_and_filter([
                        _equals_filter("main_category", "Supporting Documents"),
                        _equals_filter("source_type", "attachment"),
                    ]),
                )
            )

        else:
            # Add metadata-hint attempts as supplementary contributors, not as gates.
            if kb_domain and kb_domain in ALLOWED_METADATA["kb_domain"]:
                attempts.append(
                    RetrievalAttempt(
                        name="kb_domain_filter",
                        query=query,
                        num_results=supp_n,
                        metadata_filter=_equals_filter("kb_domain", kb_domain),
                    )
                )
            elif product in REAL_PRODUCT_FAMILIES:
                attempts.append(
                    RetrievalAttempt(
                        name="product_family_filter",
                        query=query,
                        num_results=supp_n,
                        metadata_filter=_and_filter([
                            _equals_filter("main_category", "Process Repository"),
                            _equals_filter("product", product),
                        ]),
                    )
                )
            elif section in ALLOWED_METADATA["section"]:
                attempts.append(
                    RetrievalAttempt(
                        name="section_filter",
                        query=query,
                        num_results=supp_n,
                        metadata_filter=_and_filter([
                            _equals_filter("main_category", "Process Repository"),
                            _equals_filter("section", section),
                        ]),
                    )
                )

            # Add a category-level filter if main_category is present and no
            # narrower hint was already added above.
            if (
                main_category
                and not kb_domain
                and product not in REAL_PRODUCT_FAMILIES
                and section not in ALLOWED_METADATA["section"]
            ):
                attempts.append(
                    RetrievalAttempt(
                        name="category_filter",
                        query=query,
                        num_results=supp_n,
                        metadata_filter=_equals_filter("main_category", main_category),
                    )
                )

        # Deduplicate by (query, filter, num_results).
        unique: List[RetrievalAttempt] = []
        seen_keys: set = set()
        for attempt in attempts:
            key = (attempt.query, json.dumps(attempt.metadata_filter, sort_keys=True), attempt.num_results)
            if key not in seen_keys:
                seen_keys.add(key)
                unique.append(attempt)

        return unique

    async def _call_bedrock_retrieve(
        self,
        retrieval_query: str,
        retrieval_config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        response = await asyncio.to_thread(
            self.bedrock_agent_runtime.retrieve,
            knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
            retrievalQuery={"text": retrieval_query},
            retrievalConfiguration=retrieval_config,
        )
        return response.get("retrievalResults", [])

    async def _run_all_retrieval_attempts(
        self,
        attempts: List[RetrievalAttempt],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        all_raw: List[Dict[str, Any]] = []
        attempt_logs: List[Dict[str, Any]] = []
        seen = set()

        for attempt in attempts:
            config = self._build_retrieval_config(attempt.num_results, attempt.metadata_filter)

            logger.info(
                "Retrieval attempt | name=%s | num_results=%s | filter=%s | query=%s",
                attempt.name,
                attempt.num_results,
                json.dumps(attempt.metadata_filter, ensure_ascii=False),
                attempt.query,
            )

            try:
                raw_results = await self._call_bedrock_retrieve(attempt.query, config)
            except Exception as e:
                logger.error("Retrieval attempt failed | name=%s | error=%s", attempt.name, e, exc_info=True)
                attempt_logs.append({"name": attempt.name, "error": str(e), "raw_results": 0})
                continue

            attempt_logs.append({
                "name": attempt.name,
                "raw_results": len(raw_results),
                "metadata_filter": attempt.metadata_filter,
                "query": attempt.query,
            })

            new_in_attempt = 0
            for item in raw_results:
                location = item.get("location", {})
                content_text = item.get("content", {}).get("text", "")
                fingerprint = json.dumps(location, sort_keys=True) + "::" + content_text[:200]

                if fingerprint in seen:
                    continue

                seen.add(fingerprint)
                item["_retrieval_attempt"] = attempt.name
                all_raw.append(item)
                new_in_attempt += 1

            attempt_logs[-1]["new_unique"] = new_in_attempt

            logger.info(
                "Retrieval attempt done | name=%s | raw=%s | new_unique=%s | pool_total=%s",
                attempt.name,
                len(raw_results),
                new_in_attempt,
                len(all_raw),
            )

        return all_raw, attempt_logs

    # -------------------------------------------------------------------------
    # Chunk parsing
    # -------------------------------------------------------------------------
    def _extract_uri_from_location(self, location: Dict[str, Any]) -> Optional[str]:
        if not location:
            return None

        if "s3Location" in location:
            s3 = location["s3Location"]

            if "uri" in s3:
                return s3["uri"]

            if "bucketName" in s3 and "objectKey" in s3:
                return f"s3://{s3['bucketName']}/{s3['objectKey']}"

        return location.get("uri")

    def _parse_retrieval_results(
        self,
        raw_results: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        chunks = []
        stats = {
            "skipped_no_uri": 0,
            "skipped_metadata_json": 0,
            "skipped_empty_content": 0,
        }

        for idx, item in enumerate(raw_results, start=1):
            uri = self._extract_uri_from_location(item.get("location", {}))
            metadata = item.get("metadata", {}) or {}
            score = item.get("score", 0.0) or 0.0
            content_text = (
                item.get("content", {}).get("text", "")
                or metadata.get("x-amz-bedrock-kb-description", "")
            )

            if not uri:
                stats["skipped_no_uri"] += 1
                continue

            if uri.endswith(".metadata.json"):
                stats["skipped_metadata_json"] += 1
                continue

            if not content_text.strip():
                stats["skipped_empty_content"] += 1
                continue

            title = metadata.get("file_name") or uri.split("/")[-1]
            article_number = metadata.get("article_number") or extract_article_number(uri)
            attachment_hash = metadata.get("attachment_file_hash")
            document_id = metadata.get("document_id") or attachment_hash or metadata.get("file_name") or uri

            chunks.append({
                "rank": idx,
                "score": round(float(score), 4),
                "uri": uri,
                "title": title,
                "article_num": article_number,
                "document_id": document_id,
                "metadata": metadata,
                "content": content_text,
                "content_length": len(content_text),
                "preview": content_text[:700],
                "retrieval_attempt": item.get("_retrieval_attempt"),
            })

        return chunks, stats

    def _presign_uri(self, s3_uri: str, expires: int = 3600) -> Optional[str]:
        try:
            if not s3_uri or not s3_uri.startswith("s3://"):
                return None

            bucket_key = s3_uri[5:]
            bucket, _, key = bucket_key.partition("/")

            if not bucket or not key:
                return None

            return self.s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": key},
                ExpiresIn=expires,
            )
        except Exception as e:
            logger.error("Failed to presign URI %s: %s", s3_uri, e, exc_info=True)
            return None

    # -------------------------------------------------------------------------
    # Routing and expansion
    # -------------------------------------------------------------------------
    def _article_key(self, chunk: Dict[str, Any]) -> str:
        return (
            chunk.get("article_num")
            or chunk.get("metadata", {}).get("article_number")
            or chunk.get("uri", "")
        )

    def _score_and_rank_documents(
        self,
        chunks: List[Dict[str, Any]],
        classification: Dict[str, Any],
    ) -> List[Tuple[str, float, List[Dict[str, Any]]]]:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for chunk in chunks:
            groups[self._article_key(chunk)].append(chunk)

        q = (classification.get("retrieval_query") or "").lower()
        hint_kb_domain = (classification.get("kb_domain") or "").lower()
        hint_main_category = (classification.get("main_category") or "").lower()

        # Tokens ≥2 chars so short but meaningful terms ("5g", "gsm", "jbc", "tat")
        # contribute to lexical matching rather than being silently dropped.
        query_tokens = [t for t in re.findall(r"[a-z0-9]+", q) if len(t) >= 2]

        scored = []

        for doc_key, doc_chunks in groups.items():
            # Semantic anchor — best vector score across all chunks for this document.
            semantic_score = max((c.get("score", 0) or 0) for c in doc_chunks)

            # Title / file_name lexical match (capped).
            title_text = " ".join((c.get("title") or "") for c in doc_chunks).lower()
            title_match = 0.0
            for token in query_tokens:
                if token in title_text:
                    title_match += 0.06
            title_match = min(title_match, 0.25)

            # Content text match — checks actual retrieved chunk text, not just
            # title or metadata JSON blob (capped at a lower ceiling than title).
            content_text = " ".join((c.get("content") or "") for c in doc_chunks).lower()
            content_match = 0.0
            for token in query_tokens:
                if token in content_text:
                    content_match += 0.03
            content_match = min(content_match, 0.15)

            # Small metadata hint bonus — a nudge, never a gate.  A document that
            # matches the classifier's kb_domain hint gets +0.10; main_category
            # match gets +0.05.  Total capped at 0.12 so it cannot overwhelm
            # a stronger semantic score from a different domain.
            doc_kb_domain = ""
            doc_main_category = ""
            for c in doc_chunks:
                meta = c.get("metadata") or {}
                if not doc_kb_domain:
                    doc_kb_domain = (meta.get("kb_domain") or "").lower()
                if not doc_main_category:
                    doc_main_category = (meta.get("main_category") or "").lower()

            metadata_bonus = 0.0
            if hint_kb_domain and doc_kb_domain == hint_kb_domain:
                metadata_bonus += 0.10
            elif hint_main_category and doc_main_category == hint_main_category:
                metadata_bonus += 0.05
            metadata_bonus = min(metadata_bonus, 0.12)

            # Chunk-count bonus — capped so a document with many chunks (common when
            # the no-filter attempt returns broadly) cannot overwhelm a sparser but
            # more semantically precise document.
            chunk_count_bonus = min(0.10, (len(doc_chunks) - 1) * 0.025)

            final_score = (
                semantic_score * 0.70
                + title_match
                + content_match
                + metadata_bonus
                + chunk_count_bonus
            )

            scored.append((doc_key, final_score, doc_chunks))

        scored.sort(key=lambda x: x[1], reverse=True)

        # Log top 5 document scores with component breakdown for debuggability.
        for rank, (doc_key, doc_score, doc_chunks) in enumerate(scored[:5], 1):
            top_chunk_score = max((c.get("score", 0) or 0) for c in doc_chunks)
            meta = (doc_chunks[0].get("metadata") or {}) if doc_chunks else {}
            logger.info(
                "Doc rank #%d | doc=%s | final=%.4f | semantic=%.4f | chunks=%d | kb_domain=%s",
                rank,
                doc_key,
                doc_score,
                top_chunk_score,
                len(doc_chunks),
                (meta.get("kb_domain") or ""),
            )

        return scored

    def _route_by_retrieval_signal(
        self,
        scored_docs: List[Tuple[str, float, List[Dict[str, Any]]]],
        classification: Dict[str, Any],
    ) -> Tuple[str, bool, str]:
        """
        Routes based on the score gap between the top-ranked and second-ranked
        document from _score_and_rank_documents().

        A large gap (≥0.30) means one document dominates → single_document expansion.
        A small gap means several documents are comparably relevant → multi_document.

        LLM-classified scope and rule-router-protected strategies always override
        the inferred strategy.
        """
        llm_scope = classification.get("answer_scope", "focused")
        strategy = classification.get("retrieval_strategy", "standard")
        llm_expansion = bool(classification.get("requires_document_expansion", False))

        if not scored_docs:
            return llm_scope, llm_expansion, strategy

        top_doc_key = scored_docs[0][0]
        top_doc_score = scored_docs[0][1]
        score_gap = top_doc_score - scored_docs[1][1] if len(scored_docs) >= 2 else 1.0

        logger.info(
            "Routing signal | unique_docs=%s | top_doc=%s | top_score=%.4f | score_gap=%.4f | llm_scope=%s | strategy=%s",
            len(scored_docs),
            top_doc_key,
            top_doc_score,
            score_gap,
            llm_scope,
            strategy,
        )

        if llm_scope == "overview":
            return "overview", False, "overview"

        if llm_scope == "brief":
            return "brief", False, strategy

        if llm_scope == "comprehensive":
            if strategy == "multi_document":
                return "comprehensive", True, "multi_document"
            if strategy == "single_document":
                return "comprehensive", True, "single_document"

            inferred_strategy = "single_document" if score_gap >= 0.30 else "multi_document"
            logger.info(
                "Strategy inferred from score gap | score_gap=%.4f | inferred=%s",
                score_gap,
                inferred_strategy,
            )
            return "comprehensive", True, inferred_strategy

        if llm_scope == "focused":
            if score_gap >= 0.30:
                return "comprehensive", True, "single_document"
            return "focused", False, strategy

        return llm_scope, llm_expansion, strategy

    async def _load_full_document_from_s3(
        self,
        selected_chunk: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        metadata = selected_chunk.get("metadata", {}) or {}

        article_number = (
            metadata.get("article_number")
            or selected_chunk.get("article_num")
            or extract_article_number(selected_chunk.get("uri", ""))
        )

        file_hash = metadata.get("attachment_file_hash")
        file_name = metadata.get("file_name") or selected_chunk.get("title")
        source_uri = selected_chunk.get("uri")

        if not article_number or not file_hash:
            logger.info(
                "Full document load skipped: missing article_number or attachment_file_hash | article=%s | file_hash=%s | title=%s",
                article_number,
                file_hash,
                file_name,
            )
            return None

        bucket = self._get_full_doc_bucket()
        prefix = self._get_full_doc_prefix().rstrip("/")
        s3_key = f"{prefix}/{article_number}/{file_hash}.json"

        try:
            logger.info("Loading full document from S3 | bucket=%s | key=%s", bucket, s3_key)

            response = await asyncio.to_thread(
                self.s3_client.get_object,
                Bucket=bucket,
                Key=s3_key,
            )

            data = json.loads(response["Body"].read().decode("utf-8"))
            pages = data.get("pages", []) or []

            full_chunks = []
            total_chars = 0

            for page in pages:
                text = page.get("text", "")

                if not isinstance(text, str) or not text.strip():
                    continue

                remaining_chars = MAX_FULL_DOC_CHARS - total_chars

                if remaining_chars <= 0:
                    break

                if len(text) > remaining_chars:
                    text = text[:remaining_chars]

                total_chars += len(text)
                page_number = page.get("page_number") or len(full_chunks) + 1
                page_type = page.get("type", "page")
                sheet_name = page.get("sheet_name")

                page_metadata = {
                    **metadata,
                    "article_number": article_number,
                    "file_name": data.get("file_name") or file_name,
                    "attachment_file_hash": data.get("attachment_file_hash") or file_hash,
                    "full_document_loaded": True,
                    "full_document_s3_key": s3_key,
                    "full_document_page_type": page_type,
                    "x-amz-bedrock-kb-document-page-number": page_number,
                }

                if sheet_name:
                    page_metadata["sheet_name"] = sheet_name

                full_chunks.append({
                    "rank": page_number,
                    "score": selected_chunk.get("score"),
                    "uri": source_uri,
                    "title": data.get("file_name") or file_name,
                    "article_num": article_number,
                    "document_id": data.get("attachment_file_hash") or file_hash,
                    "metadata": page_metadata,
                    "content": text,
                    "content_length": len(text),
                    "preview": text[:700],
                    "retrieval_attempt": selected_chunk.get("retrieval_attempt"),
                })

            logger.info(
                "Full document loaded | key=%s | pages=%s | chunks_loaded=%s | total_chars=%s",
                s3_key,
                len(pages),
                len(full_chunks),
                total_chars,
            )

            return full_chunks or None

        except self.s3_client.exceptions.NoSuchKey:
            logger.warning("Full document JSON not found | bucket=%s | key=%s", bucket, s3_key)
            return None

        except Exception as e:
            logger.warning("Full document load failed | bucket=%s | key=%s | error=%s", bucket, s3_key, e, exc_info=True)
            return None

    def _select_best_single_article_chunks(
        self,
        chunks: List[Dict[str, Any]],
        classification: Dict[str, Any],
        scored_docs: Optional[List[Tuple[str, float, List[Dict[str, Any]]]]] = None,
    ) -> List[Dict[str, Any]]:
        if scored_docs is None:
            scored_docs = self._score_and_rank_documents(chunks, classification)

        if not scored_docs:
            return chunks

        best_article, best_score, best_chunks = scored_docs[0]

        logger.info(
            "Best document selected for expansion | doc=%s | score=%.4f | chunks=%s",
            best_article,
            best_score,
            len(best_chunks),
        )

        best_chunks.sort(
            key=lambda c: (
                1 if (c.get("metadata", {}) or {}).get("attachment_file_hash") else 0,
                c.get("score", 0) or 0,
            ),
            reverse=True,
        )

        return best_chunks

    async def _expand_single_document(
        self,
        chunks: List[Dict[str, Any]],
        classification: Dict[str, Any],
        scored_docs: Optional[List[Tuple[str, float, List[Dict[str, Any]]]]] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        selected_chunks = self._select_best_single_article_chunks(chunks, classification, scored_docs)

        if not selected_chunks:
            return chunks, False, "no_selected_chunks"

        for selected in selected_chunks[:5]:
            full_doc_chunks = await self._load_full_document_from_s3(selected)

            if full_doc_chunks:
                doc_key = self._article_key(selected)
                logger.info(
                    "Single-doc expansion | doc=%s | status=loaded | pages=%d | chars=%d",
                    doc_key,
                    len(full_doc_chunks),
                    sum(c.get("content_length", 0) for c in full_doc_chunks),
                )
                return full_doc_chunks, True, None

        logger.info(
            "Single-doc expansion | status=not_loaded | fallback=selected_chunks | chunks=%d",
            len(selected_chunks),
        )
        return selected_chunks, False, "full_document_json_not_found_or_not_loadable"

    async def _expand_multi_documents(
        self,
        chunks: List[Dict[str, Any]],
        classification: Dict[str, Any],
        scored_docs: Optional[List[Tuple[str, float, List[Dict[str, Any]]]]] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        if scored_docs is None:
            scored_docs = self._score_and_rank_documents(chunks, classification)

        if not scored_docs:
            return chunks, False, "no_scored_articles"

        expanded_chunks: List[Dict[str, Any]] = []
        loaded_any = False
        total_chars = 0

        for article_key, score, article_chunks in scored_docs[:MAX_MULTI_DOCS_TO_EXPAND]:
            article_chunks.sort(
                key=lambda c: (
                    1 if (c.get("metadata", {}) or {}).get("attachment_file_hash") else 0,
                    c.get("score", 0) or 0,
                ),
                reverse=True,
            )

            loaded_for_article = False

            for representative in article_chunks[:3]:
                full_doc_chunks = await self._load_full_document_from_s3(representative)

                if full_doc_chunks:
                    chars_before = total_chars
                    for c in full_doc_chunks:
                        if total_chars + c.get("content_length", 0) > MAX_FULL_DOC_CHARS:
                            break
                        expanded_chunks.append(c)
                        total_chars += c.get("content_length", 0)

                    logger.info(
                        "Multi-doc expansion | doc=%s | score=%.4f | status=loaded | chars_added=%d | total_chars=%d",
                        article_key,
                        score,
                        total_chars - chars_before,
                        total_chars,
                    )
                    loaded_for_article = True
                    loaded_any = True
                    break

            if not loaded_for_article:
                chars_before = total_chars
                for c in article_chunks:
                    if total_chars + c.get("content_length", 0) > MAX_FULL_DOC_CHARS:
                        break
                    expanded_chunks.append(c)
                    total_chars += c.get("content_length", 0)

                logger.info(
                    "Multi-doc expansion | doc=%s | score=%.4f | status=chunks_only | chars_added=%d | total_chars=%d",
                    article_key,
                    score,
                    total_chars - chars_before,
                    total_chars,
                )

            if total_chars >= MAX_FULL_DOC_CHARS:
                break

        if expanded_chunks:
            return expanded_chunks, loaded_any, None if loaded_any else "used_retrieved_chunks_for_multi_doc"

        return chunks, False, "multi_doc_expansion_failed"

    # -------------------------------------------------------------------------
    # Public retrieval method
    # -------------------------------------------------------------------------
    async def retrieve_only(
        self,
        question: str,
        num_results: int = 10,
    ) -> Dict[str, Any]:
        start_time = datetime.utcnow()

        logger.info("=" * 80)
        logger.info("RETRIEVE STARTED")
        logger.info("Original question: %s", question)

        normalized_question = normalize_query(question)
        classification = await self.classify_query_metadata(question)

        attempts = self._build_retrieval_attempts(
            classification=classification,
            normalized_question=normalized_question,
            requested_num_results=num_results,
        )

        raw_results, attempt_logs = await self._run_all_retrieval_attempts(attempts)
        chunks, parse_stats = self._parse_retrieval_results(raw_results)

        logger.info(
            "Merged retrieval pool | total_chunks=%s | unique_docs=%s",
            len(chunks),
            len({self._article_key(c) for c in chunks}),
        )

        scored_docs = self._score_and_rank_documents(chunks, classification)

        answer_scope, requires_expansion, retrieval_strategy = self._route_by_retrieval_signal(scored_docs, classification)

        logger.info(
            "Routing result | answer_scope=%s | requires_expansion=%s | strategy=%s",
            answer_scope,
            requires_expansion,
            retrieval_strategy,
        )

        full_document_loaded = False
        full_document_fallback_reason = None

        if requires_expansion and chunks:
            if retrieval_strategy == "multi_document":
                chunks, full_document_loaded, full_document_fallback_reason = await self._expand_multi_documents(chunks, classification, scored_docs)
            else:
                chunks, full_document_loaded, full_document_fallback_reason = await self._expand_single_document(chunks, classification, scored_docs)

        sources = [
            {
                "rank": chunk.get("rank"),
                "score": chunk.get("score"),
                "uri": chunk.get("uri"),
                "title": chunk.get("title"),
                "article_num": chunk.get("article_num"),
                "document_id": chunk.get("document_id"),
                "metadata": chunk.get("metadata", {}),
            }
            for chunk in chunks
        ]

        total_ms = (datetime.utcnow() - start_time).total_seconds() * 1000

        logger.info(
            "RETRIEVE COMPLETED | chunks=%s | answer_scope=%s | strategy=%s | full_document_loaded=%s | fallback_reason=%s | total_ms=%s",
            len(chunks),
            answer_scope,
            retrieval_strategy,
            full_document_loaded,
            full_document_fallback_reason,
            round(total_ms, 2),
        )
        logger.info("=" * 80)

        return {
            "query": question,
            "normalized_question": normalized_question,
            "retrieval_query": classification.get("retrieval_query"),
            "classification": classification,
            "retrieval_attempts": attempt_logs,
            "metadata_filter": None,
            "num_results_requested": max(num_results, classification.get("suggested_num_results", num_results)),
            "total_chunks": len(chunks),
            "chunks": chunks,
            "sources": sources,
            "answer_scope": answer_scope,
            "retrieval_strategy": retrieval_strategy,
            "full_document_loaded": full_document_loaded,
            "full_document_fallback_reason": full_document_fallback_reason,
            "parse_stats": parse_stats,
        }

    # -------------------------------------------------------------------------
    # Generation
    # -------------------------------------------------------------------------
    def _build_context_from_chunks(self, chunks: List[Dict[str, Any]]) -> str:
        context_parts = []

        for chunk in chunks:
            context_parts.append(
                f"""
[Chunk Rank: {chunk.get("rank")}]
[Score: {chunk.get("score")}]
[Source: {chunk.get("uri")}]
[Title: {chunk.get("title")}]
[Article: {chunk.get("article_num")}]
[Document ID: {chunk.get("document_id")}]
[Metadata: {json.dumps(chunk.get("metadata", {}), ensure_ascii=False)}]

{chunk.get("content", "")}
"""
            )

        return "\n\n---\n\n".join(context_parts)

    def _build_generation_prompt(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
        answer_scope: str = "focused",
        retrieval_strategy: str = "standard",
    ) -> str:
        context = self._build_context_from_chunks(chunks)

        if answer_scope == "overview":
            scope_instruction = """
RESPONSE MODE: OVERVIEW
- The user wants a broad explanation.
- Summarize the main ideas from all relevant sources.
- Do not deep-dive into one document unless required.
"""
        elif answer_scope == "comprehensive" and retrieval_strategy == "multi_document":
            scope_instruction = """
RESPONSE MODE: COMPREHENSIVE MULTI-DOCUMENT
- The user wants complete coverage across multiple sources.
- Combine all relevant documents carefully.
- Deduplicate repeated items.
- For packages/plans/bundles/rates, produce complete grouped tables or lists.
- For TAT/timeline/SLA questions, extract only explicitly stated values.
- If a value is not specified, write "Not specified".
"""
        elif answer_scope == "comprehensive":
            scope_instruction = """
RESPONSE MODE: COMPREHENSIVE SINGLE-DOCUMENT
- The user wants a full process, manual, SOP, policy, or workflow answer.
- Extract all relevant steps, roles, approvals, conditions, exceptions, TATs, tables, and downstream stages.
- If metadata contains full_document_loaded=true, treat the context as full-document pages/sheets.
For Excel/workbook sources:
- Treat each sheet as mandatory coverage.
- First identify all sheet names/pages present in the context.
- Create a coverage checklist.
- Do not finish the answer until every sheet/page has either:
  1. a full extracted table/list, or
  2. a clear note saying the sheet had no detailed rows.
"""
        elif answer_scope == "brief":
            scope_instruction = """
RESPONSE MODE: BRIEF
- Answer directly in a short paragraph or small bullet list.
"""
        else:
            scope_instruction = """
RESPONSE MODE: FOCUSED
- Answer directly from the retrieved context.
- Include all relevant details, but stay focused on the question.
"""

        return f"""
You are Bizzy, a ProcessHub assistant for Jazz Business.
Answer using only the retrieved context.

{scope_instruction}

CORE RULES:
- Do not use external knowledge.
- Do not invent steps, prices, TATs, approvals, names, links, or policies.
- If information is missing, clearly say what is missing.
- If multiple documents conflict, mention the conflict and prefer the more specific source.
- Use Markdown tables for packages, rates, roles, TATs, timelines, or structured data.
- Include a final "Sources Used" section listing article numbers/titles used.

PROCESS / WORKFLOW RULES:
- For process, workflow, ServiceNow, lead, lock, onboarding, billing, approval, or TAT questions, include:
  A. Direct answer / main workflow.
  B. Step-by-step process.
  C. TATs / timelines if present.
  D. Required documents / inputs if present.
  E. Responsible teams / approvals if present.
  F. Important notes / exceptions if present.

CATALOG / PACKAGE RULES:
- For packages, plans, bundles, boltons, rates, or product catalog queries, check all provided sources.
- Deduplicate overlapping records.
- Group by article/product/type where helpful.
- Do not assume one source contains everything.

TAT RULES:
- Extract only explicit TAT/timeline/SLA values from the context.
- If a step has no TAT in the source, write "Not specified" rather than guessing.

Context:
<context>
{context}
</context>

User question:
<question>
{question}
</question>

Answer:
"""

    async def generate_from_chunks(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
        max_tokens: int = 8000,
        answer_scope: str = "focused",
        retrieval_strategy: str = "standard",
    ) -> Dict[str, Any]:
        if not chunks:
            return {
                "answer": "I could not find enough relevant information in the ProcessHub sources for this question.",
                "chunks_used": 0,
            }

        prompt = self._build_generation_prompt(question, chunks, answer_scope, retrieval_strategy)

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        }

        response = await asyncio.to_thread(
            self.bedrock_runtime.invoke_model,
            modelId=settings.BEDROCK_MODEL_ARN,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )

        response_body = json.loads(response["body"].read())
        answer = response_body["content"][0]["text"]

        return {
            "answer": answer,
            "chunks_used": len(chunks),
        }

    async def stream_from_chunks(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
        max_tokens: int = 8000,
        answer_scope: str = "focused",
        retrieval_strategy: str = "standard",
    ) -> AsyncGenerator[str, None]:
        """
        Async generator that yields text tokens from Claude as they arrive.
        Uses invoke_model_with_response_stream via a thread+queue bridge so the
        synchronous boto3 event iterator never blocks the FastAPI event loop.
        Yields empty string as a no-op sentinel on the rare case of an empty
        delta; callers should skip empty yields.
        """
        if not chunks:
            yield "I could not find enough relevant information in the ProcessHub sources for this question."
            return

        prompt = self._build_generation_prompt(question, chunks, answer_scope, retrieval_strategy)

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        })

        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_event_loop()

        def _run_stream() -> None:
            try:
                response = self.bedrock_runtime.invoke_model_with_response_stream(
                    modelId=settings.BEDROCK_MODEL_ARN,
                    body=body,
                    contentType="application/json",
                    accept="application/json",
                )
                for event in response["body"]:
                    raw = event.get("chunk", {}).get("bytes", b"")
                    if not raw:
                        continue
                    parsed = json.loads(raw.decode("utf-8"))
                    if (
                        parsed.get("type") == "content_block_delta"
                        and parsed.get("delta", {}).get("type") == "text_delta"
                    ):
                        text = parsed["delta"].get("text", "")
                        if text:
                            loop.call_soon_threadsafe(queue.put_nowait, text)
            except Exception as e:
                logger.error("Bedrock stream error: %s", e, exc_info=True)
                loop.call_soon_threadsafe(queue.put_nowait, f"\n\n[Stream error: {e}]")
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        t = threading.Thread(target=_run_stream, daemon=True)
        t.start()

        while True:
            token = await queue.get()
            if token is None:
                break
            yield token

    # -------------------------------------------------------------------------
    # Chat
    # -------------------------------------------------------------------------
    async def chat(
        self,
        question: str,
        session_id: Optional[str] = None,
        num_results: int = 10,
    ) -> Dict[str, Any]:
        start_time = datetime.utcnow()

        if is_inappropriate(question):
            return {
                "answer": "I can only assist with Jazz Business process and product queries. Please ask a work-related question.",
                "sources": [],
                "chunks": [],
                "session_id": session_id,
                "metadata": {"type": "rejected_inappropriate"},
            }

        if is_conversational(question):
            return {
                "answer": "Hi there! I am Bizzy, your ProcessHub assistant. What can I help you with today?",
                "sources": [],
                "chunks": [],
                "session_id": session_id,
                "metadata": {"type": "conversational"},
            }

        retrieval = await self.retrieve_only(
            question=question,
            num_results=num_results,
        )

        chunks = retrieval["chunks"]
        answer_scope = retrieval["answer_scope"]
        retrieval_strategy = retrieval.get("retrieval_strategy", "standard")

        generation = await self.generate_from_chunks(
            question=question,
            chunks=chunks,
            answer_scope=answer_scope,
            retrieval_strategy=retrieval_strategy,
        )

        sources = self._deduplicate_sources(retrieval["sources"])[:3]
        total_ms = (datetime.utcnow() - start_time).total_seconds() * 1000

        if getattr(settings, "ENABLE_QUERY_LOGGING", False):
            await self._log_to_s3(
                query=question,
                answer=generation["answer"],
                session_id=session_id,
                chunks=chunks,
                metadata={
                    "normalized_question": retrieval["normalized_question"],
                    "retrieval_query": retrieval["retrieval_query"],
                    "classification": retrieval["classification"],
                    "retrieval_attempts": retrieval["retrieval_attempts"],
                    "answer_scope": answer_scope,
                    "retrieval_strategy": retrieval_strategy,
                    "full_document_loaded": retrieval.get("full_document_loaded"),
                    "full_document_fallback_reason": retrieval.get("full_document_fallback_reason"),
                    "parse_stats": retrieval.get("parse_stats"),
                    "total_ms": round(total_ms, 2),
                },
            )

        return {
            "answer": generation["answer"],
            "sources": sources,
            "chunks": chunks,
            "session_id": session_id,
            "metadata": {
                "normalized_question": retrieval["normalized_question"],
                "retrieval_query": retrieval["retrieval_query"],
                "classification": retrieval["classification"],
                "retrieval_attempts": retrieval["retrieval_attempts"],
                "metadata_filter": retrieval.get("metadata_filter"),
                "num_results_requested": retrieval["num_results_requested"],
                "total_chunks": retrieval["total_chunks"],
                "chunks_used": generation["chunks_used"],
                "answer_scope": answer_scope,
                "retrieval_strategy": retrieval_strategy,
                "full_document_loaded": retrieval.get("full_document_loaded"),
                "full_document_fallback_reason": retrieval.get("full_document_fallback_reason"),
                "parse_stats": retrieval.get("parse_stats"),
                "total_ms": round(total_ms, 2),
            },
        }

    def _deduplicate_sources(self, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        unique_sources = []

        for source in sources:
            uri = source.get("uri")

            if not uri or uri in seen:
                continue

            source = dict(source)
            source["url"] = self._presign_uri(uri)
            seen.add(uri)
            unique_sources.append(source)

        for idx, source in enumerate(unique_sources, start=1):
            source["rank"] = idx
            source["is_primary"] = idx == 1

        return unique_sources

    async def _log_to_s3(
        self,
        query: str,
        answer: str,
        session_id: Optional[str],
        chunks: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        try:
            if not getattr(settings, "ENABLE_QUERY_LOGGING", False):
                return

            if not settings.LOG_BUCKET_NAME:
                logger.warning("S3 logging skipped: LOG_BUCKET_NAME missing")
                return

            now = datetime.utcnow()
            date_folder = now.strftime("%Y-%m-%d")
            file_timestamp = now.strftime("%H-%M-%S-%f")[:-3]
            s3_key = f"{settings.LOG_PREFIX}/{date_folder}/{file_timestamp}.json"

            log_data = {
                "timestamp": now.isoformat(),
                "query": query,
                "session_id": session_id or "no-session",
                "answer": answer,
                "metadata": metadata or {},
                "total_chunks": len(chunks),
                "chunks": chunks,
            }

            await asyncio.to_thread(
                self.s3_client.put_object,
                Bucket=settings.LOG_BUCKET_NAME,
                Key=s3_key,
                Body=json.dumps(log_data, indent=2, ensure_ascii=False),
                ContentType="application/json",
            )

        except Exception as e:
            logger.error("Failed to log query to S3: %s", e, exc_info=True)

    # -------------------------------------------------------------------------
    # Bedrock KB sync trigger
    # -------------------------------------------------------------------------
    def sync_knowledge_base(self) -> Dict[str, Any]:
        if not settings.DATA_SOURCE_ID:
            raise ValueError("DATA_SOURCE_ID not configured")

        response = self.bedrock_agent.start_ingestion_job(
            knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
            dataSourceId=settings.DATA_SOURCE_ID,
        )

        job = response["ingestionJob"]

        return {
            "job_id": job["ingestionJobId"],
            "status": job["status"],
            "knowledge_base_id": settings.KNOWLEDGE_BASE_ID,
            "data_source_id": settings.DATA_SOURCE_ID,
        }
