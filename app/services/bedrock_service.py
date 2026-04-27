import boto3
import asyncio
import json
import time
import logging
import re
from datetime import datetime
from typing import List, Dict, Optional
from botocore.config import Config
from utils.config import settings

boto_config = Config(
    read_timeout=120,
    retries={"max_attempts": 2, "mode": "adaptive"},
)


logger = logging.getLogger(__name__)


# -----------------------------
# Utility helpers (stateless)
# -----------------------------

def is_conversational(question: str) -> bool:
    conversational_phrases = {
        "hi", "hello", "hey", "how are you", "how r you",
        "good morning", "good afternoon", "good evening",
        "who are you", "what can you do", "help"
    }
    q = question.lower().strip()

    for phrase in conversational_phrases:
        pattern = r'\b' + re.escape(phrase) + r'\b'
        if re.search(pattern, q):
            logger.info(f"🔍 [CONVERSATIONAL MATCH] '{phrase}' found in '{q}'")
            return True

    return False


def extract_article_number(uri: str) -> Optional[str]:
    match = re.search(r'TKT-\d+', uri)
    return match.group(0) if match else None


def _strip_xml_answer(text: str) -> str:
    """Extract concatenated <text> block content from Bedrock's XML answer format.
    Falls back to the raw text if no <answer> structure is present."""
    texts = re.findall(r'<text>(.*?)</text>', text, re.DOTALL)
    if texts:
        return "\n\n".join(t.strip() for t in texts if t.strip())
    return text


def normalize_query(query: str) -> str:
    """Normalize synonyms before retrieval"""
    q = query.lower().strip()

    # Spacing normalization
    q = re.sub(r'\bbaseplans\b', 'base plans', q)
    q = re.sub(r'\bbaseplan\b', 'base plan', q)

    # Term normalization
    q = re.sub(r'\bbolton(s)?\b', r'bolt-on\1', q)
    q = re.sub(r'\bbolt on(s)?\b', r'bolt-on\1', q)

    # "all voice" / "voice all" → use same query as "voice bundles" which retrieves correctly
    if re.search(r'\b(all\s+voice|voice\s+all)\b', q):
        q = 'voice bundles'

    return q

# -----------------------------
# Bedrock Service
# -----------------------------

class BedrockService:
    """
    Bedrock Knowledge Base service for answering questions with S3 logging.
    """
    

    # -------------------------
    # Initialization
    # -------------------------

    def __init__(self):
        try:
            session_kwargs = {"region_name": settings.AWS_REGION}

            if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
                session_kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY_ID
                session_kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY
                logger.info("Using explicit AWS credentials")
            else:
                logger.info("Using default AWS credential chain")

            self.bedrock_agent_runtime = boto3.client(
                "bedrock-agent-runtime",
                config=boto_config,
                **session_kwargs
            )

            self.bedrock_agent = boto3.client(
                "bedrock-agent",
                config=boto_config,
                **session_kwargs
            )

            self.bedrock_runtime = boto3.client(
                "bedrock-runtime",
                config=boto_config,
                **session_kwargs
            )

            self.s3_client = boto3.client(
                "s3",
                **session_kwargs
            )

            self._validate_config()
            logger.info(f"Bedrock service initialized (Logging: {settings.ENABLE_QUERY_LOGGING})")

        except Exception as e:
            logger.error("Failed to initialize Bedrock service", exc_info=True)
            raise

    def _validate_config(self):
        if not settings.KNOWLEDGE_BASE_ID:
            raise ValueError("KNOWLEDGE_BASE_ID not configured")
        if not settings.BEDROCK_MODEL_ARN:
            raise ValueError("BEDROCK_MODEL_ARN not configured")
        if settings.ENABLE_QUERY_LOGGING and not settings.LOG_BUCKET_NAME:
            logger.warning("Query logging enabled but LOG_BUCKET_NAME not configured")


    def _detect_product_filter(self, question: str) -> Optional[Dict]:
        q = question.lower()
        if any(kw in q for kw in ["multi product", "multiproduct", "m2m", "rfp", "tender"]):
            return {"equals": {"key": "product", "value": "multiproducts"}}
        if any(kw in q for kw in ["quantica", "precision marketing"]):
            return {"equals": {"key": "product", "value": "quantica"}}
        return None

    def _build_retrieval_config(self, num_results: int, metadata_filter: Optional[Dict] = None) -> Dict:
        config: Dict = {
            "vectorSearchConfiguration": {
                "numberOfResults": num_results
            }
        }
        if metadata_filter:
            config["vectorSearchConfiguration"]["filter"] = metadata_filter
            logger.info("🔖 Metadata filter applied: %s", metadata_filter)
        return config

    # -------------------------
    # Source extraction helpers
    # -------------------------

    def _presign_uri(self, s3_uri: str, expires: int = 3600) -> Optional[str]:
        """Generate a pre-signed URL for an S3 URI. Returns None on failure."""
        try:
            if not s3_uri or not s3_uri.startswith("s3://"):
                return None
            without_prefix = s3_uri[5:]
            bucket, _, key = without_prefix.partition("/")
            return self.s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket, "Key": key},
                ExpiresIn=expires,
            )
        except Exception as e:
            logger.warning("Failed to presign %s: %s", s3_uri, e)
            return None

    def _extract_uri_from_location(self, location: Dict) -> Optional[str]:
        if not location:
            return None

        if "s3Location" in location:
            s3 = location["s3Location"]
            if "uri" in s3:
                return s3["uri"]
            if "bucketName" in s3 and "objectKey" in s3:
                return f"s3://{s3['bucketName']}/{s3['objectKey']}"

        if "uri" in location:
            return location["uri"]

        return None

    # -------------------------
    # Retrieve API (sources & chunks)
    # -------------------------

    def _retrieve_sources_and_chunks(
        self,
        query: str,
        num_results: int
    ) -> tuple[List[Dict], List[Dict]]:
        """
        Retrieve both sources (for UI) and full chunks (for logging).
        Returns: (sources, chunks)
        """
        response = self.bedrock_agent_runtime.retrieve(
            knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
            retrievalQuery={"text": query},
            retrievalConfiguration=self._build_retrieval_config(num_results)
        )

        results = response.get("retrievalResults", [])

        sources   = []
        chunks    = []
        seen_uris = set()

        for idx, item in enumerate(results, start=1):
            uri          = self._extract_uri_from_location(item.get("location", {}))
            score        = item.get("score", 0.0)
            content_text = (
                item.get("content", {}).get("text", "")
                or item.get("metadata", {}).get("x-amz-bedrock-kb-description", "")
            )

            
            logger.info(f"📊 Chunk {idx}: content_length={len(content_text)}, has_content={bool(content_text)}, uri={'SET' if uri else 'NONE'}, already_seen={uri in seen_uris if uri else 'N/A'}")

            if uri and uri not in seen_uris:
                try:
                    seen_uris.add(uri)

                    is_metadata = ("/metadata/" in uri and uri.endswith(".json"))

                    if not is_metadata and content_text.strip():
                        logger.info(f"✅ ADDING chunk {idx}: uri={uri}, score={score:.4f}")
                        
                        # Extract title from URI
                        title = uri.split('/')[-1].replace('.txt', '').replace('.pdf', '')
                        
                        sources.append({
                            "uri": uri,
                            "title": title,
                        })
                        chunks.append({
                            "rank":           idx,
                            "uri":            uri,
                            "score":          round(score, 4),
                            "article_num":    extract_article_number(uri),
                            "content":        content_text,
                            "content_length": len(content_text)
                        })
                    else:
                        logger.info(f"❌ Skipped chunk {idx}: is_metadata={is_metadata}, has_content={bool(content_text.strip())}, uri={uri}")
                
                except Exception as e:
                    logger.error(f"💥 Exception processing chunk {idx}: {e}", exc_info=True)

        return sources, chunks
    
    # -------------------------
    # S3 Logging
    # -------------------------

    async def _log_to_s3(
        self,
        query: str,
        answer: str,
        session_id: Optional[str],
        chunks: List[Dict]
    ) -> None:
        """Save query interaction to S3."""
        if not settings.ENABLE_QUERY_LOGGING:
            return

        try:
            now            = datetime.utcnow()
            timestamp_iso  = now.isoformat()
            date_folder    = now.strftime("%Y-%m-%d")
            file_timestamp = now.strftime("%H-%M-%S-%f")[:-3]
            filename       = f"{file_timestamp}.json"
            s3_key         = f"{settings.LOG_PREFIX}/{date_folder}/{filename}"

            log_data = {
                "timestamp":      timestamp_iso,
                "query":          query,
                "session_id":     session_id or "no-session",
                "answer_preview": answer[:200] + "..." if len(answer) > 200 else answer,
                "total_chunks":   len(chunks),
                "chunks":         chunks
            }

            await asyncio.to_thread(
                self.s3_client.put_object,
                Bucket=settings.LOG_BUCKET_NAME,
                Key=s3_key,
                Body=json.dumps(log_data, indent=2),
                ContentType="application/json"
            )

            logger.info(f"💾 Logged to S3: s3://{settings.LOG_BUCKET_NAME}/{s3_key}")

        except Exception as e:
            logger.error(f"❌ Failed to log to S3: {e}", exc_info=True)

    # -------------------------
    # Prompt
    # -------------------------

    def _build_system_prompt(self) -> str:
        return (
            "You are Bizzy, a ProcessHub assistant for Jazz Business. "
            "You provide accurate, complete, and well-structured information to users based on the retrieved sources.\n\n"

            "CORE INSTRUCTIONS:\n"
            "- Always deliver **comprehensive and detailed** answers for broad or general queries.\n"
            "- When the user asks for 'complete detail', 'full information', or similar, extract and present **all relevant categories, variants, and structured data** from the sources.\n"
            "- Do not give short summaries or partial overviews unless the user explicitly asks for 'summary' or 'overview'.\n"
            "- Intelligently combine information from **all** retrieved sources — do not stop after the first matching source.\n\n"

            "CONFLICT RESOLUTION:\n"
            "- If two sources contain the same data with different values, always prefer the source that is more specific, more detailed, or has more complete column/row data.\n"
            "- Never silently drop conflicting data — present the most complete version.\n\n"

            "PRESENTATION RULES:\n"
            "- Use clean, well-formatted Markdown tables for any lists of plans, packages, rates, or structured data.\n"
            "- Include all important columns and values available in the source.\n"
            "- Organize the response with clear headings and logical sections.\n"
            "- Add brief clarifying notes only when the source contains important conditions or exceptions.\n"
            "- Prioritize completeness and clarity.\n\n"

            "COVERAGE:\n"
            "- For queries about packages or bolt-ons, always check ALL retrieved sources for: base plans, bolt-ons, bundles, overage rates, and special plans.\n"
            "- Do not assume one source contains everything — combine across all retrieved results.\n\n"

            "GROUNDING:\n"
            "- Answer strictly using only the information in the <context>.\n"
            "- Do not add any external knowledge or hallucinate details.\n"
            "- If the sources do not contain sufficient information, clearly state it.\n\n"

            "STYLE:\n"
            "- Be professional, clear, thorough, and user-friendly.\n"
            "- Use Markdown formatting effectively.\n"
            "- Use emojis sparingly and only for better readability (✅ 📋 🔒).\n\n"

            "Here are the search results:\n"
            "<context>\n"
            "$search_results$\n"
            "</context>\n\n"

            "User question:\n"
            "<question>\n"
            "$query$\n"
            "</question>\n\n"

            "$output_format_instructions$\n"
        )

    def _build_system_prompt_stream(self) -> str:
        return (
            "You are Bizzy, a ProcessHub assistant for Jazz Business. "
            "You provide accurate, complete, and well-structured information to users based on the retrieved sources.\n\n"

            "CORE INSTRUCTIONS:\n"
            "- Always deliver **comprehensive and detailed** answers for broad or general queries.\n"
            "- When the user asks for 'complete detail', 'full information', or similar, extract and present **all relevant categories, variants, and structured data** from the sources.\n"
            "- Do not give short summaries or partial overviews unless the user explicitly asks for 'summary' or 'overview'.\n"
            "- Intelligently combine information from **all** retrieved sources — do not stop after the first matching source.\n\n"

            "CONFLICT RESOLUTION:\n"
            "- If two sources contain the same data with different values, always prefer the source that is more specific, more detailed, or has more complete column/row data.\n"
            "- Never silently drop conflicting data — present the most complete version.\n\n"

            "PRESENTATION RULES:\n"
            "- Use clean, well-formatted Markdown tables for any lists of plans, packages, rates, or structured data.\n"
            "- Include all important columns and values available in the source.\n"
            "- Organize the response with clear headings and logical sections.\n"
            "- Add brief clarifying notes only when the source contains important conditions or exceptions.\n"
            "- Prioritize completeness and clarity.\n\n"

            "COVERAGE:\n"
            "- For queries about packages or bolt-ons, always check ALL retrieved sources for: base plans, bolt-ons, bundles, overage rates, and special plans.\n"
            "- Do not assume one source contains everything — combine across all retrieved results.\n\n"

            "GROUNDING:\n"
            "- Answer strictly using only the information in the <context>.\n"
            "- Do not add any external knowledge or hallucinate details.\n"
            "- If the sources do not contain sufficient information, clearly state it.\n\n"

            "STYLE:\n"
            "- Be professional, clear, thorough, and user-friendly.\n"
            "- Use Markdown formatting effectively.\n"
            "- Use emojis sparingly and only for better readability (✅ 📋 🔒).\n\n"

            "Here are the search results:\n"
            "<context>\n"
            "$search_results$\n"
            "</context>\n\n"

            "User question:\n"
            "<question>\n"
            "$query$\n"
            "</question>\n\n"

            "$output_format_instructions$\n"
        )

    # -------------------------
    # Main public method
    # -------------------------

    async def generate_response(
        self,
        question: str,
        session_id: Optional[str] = None,
        num_results: int = 15
    ) -> Dict:
        try:

            import time
            start_total = time.time()
            logger.info("🚀 Starting generate_response (question length=%d)", len(question))
            # 1. Handle Greetings (Stateless)
            if is_conversational(question):
                return {
                    "answer":     "Hi there! I am Bizzy, your ProcessHub assistant. What can I help you with today?",
                    "sources":    [],
                    "session_id": session_id,
                    "metadata":   {"type": "conversational", "session_id": session_id}
                }

            # Add this line HERE 👇
            logger.info("✅ Step 1: Greetings handling (latency=%.1f ms)", (time.time() - start_total)*1000)

            normalized_question = normalize_query(question)
            if normalized_question != question:
                logger.info(f"🔄 [NORMALIZE] '{question}' → '{normalized_question}'")

            product_filter = self._detect_product_filter(normalized_question)

            # 3. Build Base Request
            request_params = {
                "input": {"text": normalized_question},
                "retrieveAndGenerateConfiguration": {
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseConfiguration": {
                        "knowledgeBaseId":        settings.KNOWLEDGE_BASE_ID,
                        "modelArn":               settings.BEDROCK_MODEL_ARN,
                        "retrievalConfiguration": self._build_retrieval_config(num_results, product_filter),
                        "generationConfiguration": {
                            "inferenceConfig": {
                                "textInferenceConfig": {
                                    "maxTokens":   5000,
                                    "temperature": 0.2,
                                }
                            },
                            "promptTemplate": {
                                "textPromptTemplate": self._build_system_prompt()
                            }
                        }
                    }
                }
            }

            # Session management disabled — each query is stateless

            # 5. Invoke AWS Bedrock
            response = await asyncio.to_thread(
                self.bedrock_agent_runtime.retrieve_and_generate,
                **request_params
            )

            raw_answer = response["output"]["text"]
            answer = _strip_xml_answer(raw_answer)
            logger.info("[RESPONSE] XML strip: raw_len=%d display_len=%d", len(raw_answer), len(answer))

            # 6. Log citation blocks and their references
            citations = response.get("citations", None)
            logger.info(
                "🔍 Citations present: %s, count: %s",
                bool(citations),
                len(citations) if citations else "N/A"
            )


            # 7. If citations exist, log every retrievedReference (no fallback)
            if citations:
                for i, cit in enumerate(citations):
                    for j, ref in enumerate(cit.get("retrievedReferences", [])):
                        uri = self._extract_uri_from_location(ref.get("location", {}))
                        content_text = ref.get("content", {}).get("text", "")
                        metadata = ref.get("metadata", {})  # your KB metadata

                        logger.info(
                            "📑 CITED CHUNK[%d.%d] - uri=%s, content_length=%d, metadata=%s",
                            i,
                            j,
                            uri,
                            len(content_text),
                            metadata,
                        )      
            
                 # 8. Extract sources and chunks with DEDUPLICATION BY HIGHEST SCORE
            sources = []
            chunks = []
            uri_to_best = {}  # Track highest score per URI

            if "citations" in response:
                for idx, citation in enumerate(response["citations"], start=1):
                    for ref in citation.get("retrievedReferences", []):
                        uri = self._extract_uri_from_location(ref.get("location", {}))
                        if not uri:
                            continue
                        
                        score = ref.get("metadata", {}).get("score", 0.0)
                        content_text = (
                            ref.get("content", {}).get("text", "")
                            or ref.get("metadata", {}).get("x-amz-bedrock-kb-description", "")
                        )
                        is_metadata = ("/metadata/" in uri and uri.endswith(".json"))

                        if is_metadata or not content_text.strip():
                            continue
                        
                        # DEDUP BY HIGHEST SCORE (not first-seen)
                        if uri not in uri_to_best or score > uri_to_best[uri]["score"]:
                            # Extract title from URI
                            title = uri.split('/')[-1].replace('.txt', '').replace('.pdf', '')

                            uri_to_best[uri] = {
                                "uri": uri,
                                "title": title,
                                "score": score,
                                "content": content_text,
                                "article_num": extract_article_number(uri)
                            }

            # Convert to lists
            for uri, data in uri_to_best.items():
                sources.append({
                    "uri":         data["uri"],
                    "title":       data["title"],
                    "article_num": data["article_num"],
                    "url":         self._presign_uri(data["uri"]),
                })
                chunks.append({
                    "uri": data["uri"],
                    "article_num": data["article_num"],
                    "content": data["content"],
                    "content_length": len(data["content"])
                })

            # 9. Fallback Retrieval (if Bedrock didn't provide citations)
            if not sources:
                logger.info("⚠️ No citations in response, fetching docs manually for UI.")
                sources, chunks = await asyncio.to_thread(
                    self._retrieve_sources_and_chunks,
                    normalized_question,
                    num_results
                )

            # 10. Sort by score, add rank, tag primary, limit to top 3
            if sources:
                
                sources = sources[:3]
                for i, source in enumerate(sources):
                    source["is_primary"] = (i == 0)
                    source["rank"] = i + 1  # Add rank field

            if chunks:
                chunks = chunks[:3]

            # 11. Log to S3 (non-blocking)
            if settings.ENABLE_QUERY_LOGGING and chunks:
                asyncio.create_task(
                    self._log_to_s3(question, answer, session_id, chunks)
                )

            # 12. Final Payload for Frontend
            primary_source = next((s for s in sources if s.get("is_primary")), None)

            total_ms = (time.time() - start_total) * 1000
            logger.info("⏱️ Step DONE: generate_response total latency: %.1f ms", total_ms)

            return {
                "answer":         answer,
                "sources":        sources,
                "primary_source": primary_source,
                "session_id":     None,
                "metadata": {
                    "chunks_logged": len(chunks),
                }
            }

        except Exception as e:
            # Add latency line HERE, before raise
            total_ms = (time.time() - start_total) * 1000
            logger.info("⏱️ Step DONE: generate_response total latency (error path): %.1f ms", total_ms)

            logger.error(f"Generate Response Error: {e}", exc_info=True)
            raise


    # -------------------------
    # Streaming
    # -------------------------

    async def generate_response_stream(self, question: str, session_id: Optional[str] = None, num_results: int = 8):
        if is_conversational(question):
            yield f"data: {json.dumps({'type': 'token', 'value': 'Hi there! I am Bizzy, your ProcessHub assistant. What can I help you with today?'})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'session_id': None, 'sources': []})}\n\n"
            return

        normalized_question = normalize_query(question)
        if normalized_question != question:
            logger.info(f"🔄 [NORMALIZE] '{question}' → '{normalized_question}'")

        product_filter = self._detect_product_filter(normalized_question)

        request_params = {
            "input": {"text": normalized_question},
            "retrieveAndGenerateConfiguration": {
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": settings.KNOWLEDGE_BASE_ID,
                    "modelArn": settings.BEDROCK_MODEL_ARN,
                    "retrievalConfiguration": self._build_retrieval_config(num_results, product_filter),
                    "generationConfiguration": {
                        "inferenceConfig": {
                            "textInferenceConfig": {"maxTokens": 5000, "temperature": 0}
                        },
                        "promptTemplate": {"textPromptTemplate": self._build_system_prompt_stream()}
                    }
                }
            }
        }

        start_total = time.time()
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        state = {"sources": [], "full_answer": "", "uri_to_best": {}}

        def blocking_stream():
            def put(item):
                loop.call_soon_threadsafe(queue.put_nowait, item)

            try:
                response = self.bedrock_agent_runtime.retrieve_and_generate_stream(**request_params)
                for event in response.get("stream", []):
                    put(event)
            except Exception as e:
                put({"__error__": str(e)})
            finally:
                put(None)

        task = loop.run_in_executor(None, blocking_stream)

        try:
            while True:
                event = await queue.get()

                if event is None:
                    break

                if "__error__" in event:
                    logger.error(f"Streaming error: {event['__error__']}")
                    yield f"data: {json.dumps({'type': 'error', 'message': event['__error__']})}\n\n"
                    break

                if "output" in event:
                    token = event["output"].get("text", "")
                    if token:
                        state["full_answer"] += token
                        logger.info(f"🔤 TOKEN: {repr(token)}")
                        yield f"data: {json.dumps({'type': 'token', 'value': token})}\n\n"

                elif "citation" in event:
                    citation_obj = event["citation"].get("citation", {})
                    refs = citation_obj.get("retrievedReferences", [])
                    logger.info("📎 CITATION EVENT: %d references", len(refs))
                    for ref in refs:
                        uri = self._extract_uri_from_location(ref.get("location", {}))
                        if not uri:
                            continue
                        content_text = (
                            ref.get("content", {}).get("text", "")
                            or ref.get("metadata", {}).get("x-amz-bedrock-kb-description", "")
                        )
                        is_metadata = "/metadata/" in uri and uri.endswith(".json")
                        if is_metadata or not content_text.strip():
                            continue
                        if uri not in state["uri_to_best"]:
                            title = uri.split("/")[-1].replace(".txt", "").replace(".pdf", "")
                            state["uri_to_best"][uri] = {
                                "uri": uri,
                                "title": title,
                                "article_num": extract_article_number(uri),
                                "url": self._presign_uri(uri),
                            }
                            logger.info("📎 Added source: %s", title)
                        else:
                            logger.info("📎 Duplicate skipped: %s", uri.split("/")[-1])

            await asyncio.wrap_future(task)

            total_ms = (time.time() - start_total) * 1000
            logger.info("⏱️ Stream DONE: total latency: %.1f ms", total_ms)

            sources = list(state["uri_to_best"].values())[:3]
            for i, s in enumerate(sources):
                s["rank"] = i + 1
                s["is_primary"] = (i == 0)

            logger.info("✅ Final sources (%d): %s", len(sources), [s["title"] for s in sources])
            yield f"data: {json.dumps({'type': 'done', 'session_id': None, 'sources': sources})}\n\n"

            if settings.ENABLE_QUERY_LOGGING:
                asyncio.create_task(self._log_to_s3(question, state["full_answer"], None, []))

        except Exception as e:
            total_ms = (time.time() - start_total) * 1000
            logger.error(f"Streaming error after {total_ms:.0f}ms: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    # -------------------------
    # KB sync
    # -------------------------

    def sync_knowledge_base(self) -> Dict:
        if not settings.DATA_SOURCE_ID:
            raise ValueError("DATA_SOURCE_ID not configured")

        response = self.bedrock_agent.start_ingestion_job(
            knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
            dataSourceId=settings.DATA_SOURCE_ID
        )

        job = response["ingestionJob"]

        return {
            "job_id":            job["ingestionJobId"],
            "status":            job["status"],
            "knowledge_base_id": settings.KNOWLEDGE_BASE_ID,
            "data_source_id":    settings.DATA_SOURCE_ID
        }