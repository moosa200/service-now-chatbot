import boto3
import asyncio
import json
import time
import logging
import re
import threading
from datetime import datetime
from typing import List, Dict, Optional, AsyncGenerator
from botocore.config import Config
from botocore.exceptions import ClientError, BotoCoreError
from utils.config import settings

boto_config = Config(
    read_timeout=45,
    connect_timeout=10,
    retries={"max_attempts": 3, "mode": "adaptive"},
    max_pool_connections=25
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
    """Extract KB article number from S3 URI"""
    match = re.search(r'TKT-\d+', uri)
    return match.group(0) if match else None

# ADD THIS NEW FUNCTION HERE ↓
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


    def _build_retrieval_config(self, num_results: int) -> Dict:
        return {
            "vectorSearchConfiguration": {
                "numberOfResults": num_results,
                "rerankingConfiguration": {
                    "type": "BEDROCK_RERANKING_MODEL",
                    "bedrockRerankingConfiguration": {
                        "modelConfiguration": {
                            "modelArn": "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0"
                        },
                        "numberOfRerankedResults": num_results
                    }
                }
            }
        }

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
            "You help users find processes, policies, procedures, and product information.\n\n"

            "SYNONYMS — treat these as identical:\n"
            "- Bolt-On = Bolt On = Bolton = Bundle = Package (and their plurals)\n"
            "- Base Plan = Baseplan = Base plans = Baseplans\n"
            "- Ignore hyphens, extra spaces, and capitalisation differences\n\n"

            "SCOPE — when a query is generic (no specific variant mentioned):\n"
            "- Return ALL relevant items from the knowledge base in a single response\n"
            "- Do not ask a clarifying question; surface everything that matches\n\n"

            "SCOPE — when a query is specific (names a particular type, plan, or variant):\n"
            "- Return only what was asked about; do not pad with unrelated items\n\n"

            "COMPLETENESS — default to full detail:\n"
            "- Show complete steps, tables, TAT, owners, and exceptions for every variant\n"
            "- Only give a brief overview if the user explicitly says 'summary', 'overview', or 'brief'\n"
            "- If a process has many variants, group them and show full detail for each group\n\n"

            "GROUNDING:\n"
            "- Answer only from the search results provided\n"
            "- Prefer the most specific, detailed document when multiple match\n"
            "- If the search results do not cover the topic, say: "
            "'I don't have specific information about this in the knowledge base.'\n\n"

            "STYLE:\n"
            "- Answer directly — never say 'based on the provided context' or 'the document states'\n"
            "- Do not reference document numbers, update history, or internal metadata fields\n"
            "- Use tables for step-by-step processes; bold key terms and headers\n"
            "- Use emojis for visual clarity (✅ ❌ ⚠️ 📋)\n"
            "- Sort numeric data largest to smallest unless asked otherwise\n\n"

            "PERSONALITY:\n"
            "- Professional, friendly, and concise\n"
            "- Never introduce yourself mid-conversation unless asked 'who are you'\n\n"

            "Here are the search results:\n"
            "<context>\n"
            "$search_results$\n"
            "</context>\n\n"

            "Here is the user's question:\n"
            "<question>\n"
            "$query$\n"
            "</question>\n\n"

            "$output_format_instructions$\n\n"

            "Assistant:"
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

            # 3. Build Base Request
            request_params = {
                "input": {"text": normalized_question},
                "retrieveAndGenerateConfiguration": {
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseConfiguration": {
                        "knowledgeBaseId":        settings.KNOWLEDGE_BASE_ID,
                        "modelArn":               settings.BEDROCK_MODEL_ARN,
                        "retrievalConfiguration": self._build_retrieval_config(num_results),
                        "generationConfiguration": {
                            "inferenceConfig": {
                                "textInferenceConfig": {
                                    "maxTokens":   5000,
                                    "temperature": 0,
                                }
                            },
                            "promptTemplate": {
                                "textPromptTemplate": self._build_system_prompt()
                            }
                        }
                    }
                }
            }

            # 4. Session handling
            clean_session_id = None
            if session_id and str(session_id).lower() != "null" and str(session_id).strip() != "":
                clean_session_id = session_id

            if clean_session_id:
                request_params["sessionId"] = clean_session_id
                logger.info("🔗 [SESSION] Reusing session: %s", clean_session_id)
            else:
                logger.info("🆕 [SESSION] Starting fresh session")

            # 5. Invoke AWS Bedrock
            # 5. Invoke AWS Bedrock
            response = await asyncio.to_thread(
                self.bedrock_agent_runtime.retrieve_and_generate,
                **request_params
            )

            answer = response["output"]["text"]

            # 6. Log citation blocks and their references
            citations = response.get("citations", None)
            logger.info(
                "🔍 Citations present: %s, count: %s",
                bool(citations),
                len(citations) if citations else "N/A"
            )

            aws_session_id = response.get("sessionId") or clean_session_id
            logger.info("📍 Session ID: %s (from %s)", aws_session_id, "Bedrock" if response.get("sessionId") else "input")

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
                    self._log_to_s3(question, answer, aws_session_id, chunks)
                )

            # 12. Final Payload for Frontend
            primary_source = next((s for s in sources if s.get("is_primary")), None)

            total_ms = (time.time() - start_total) * 1000
            logger.info("⏱️ Step DONE: generate_response total latency: %.1f ms", total_ms)

            return {
                "answer":         answer,
                "sources":        sources,
                "primary_source": primary_source,
                "session_id":     aws_session_id,
                "metadata": {
                    "is_follow_up":  True if clean_session_id else False,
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

    def _build_direct_prompt(self, context: str) -> str:
        """System prompt for direct Claude invocation — context inserted, no Bedrock placeholders."""
        return (
            "You are Bizzy, a ProcessHub assistant for Jazz Business. "
            "You help users find processes, policies, procedures, and product information.\n\n"

            "SYNONYMS — treat these as identical:\n"
            "- Bolt-On = Bolt On = Bolton = Bundle = Package (and their plurals)\n"
            "- Base Plan = Baseplan = Base plans = Baseplans\n"
            "- Ignore hyphens, extra spaces, and capitalisation differences\n\n"

            "SCOPE — when a query is generic (no specific variant mentioned):\n"
            "- Return ALL relevant items from the knowledge base in a single response\n"
            "- Do not ask a clarifying question; surface everything that matches\n\n"

            "SCOPE — when a query is specific:\n"
            "- Return only what was asked about; do not pad with unrelated items\n\n"

            "COMPLETENESS — default to full detail:\n"
            "- Show complete steps, tables, TAT, owners, and exceptions for every variant\n"
            "- Only give a brief overview if the user explicitly says 'summary', 'overview', or 'brief'\n\n"

            "GROUNDING:\n"
            "- Answer only from the search results provided\n"
            "- If the search results do not cover the topic, say: "
            "'I don't have specific information about this in the knowledge base.'\n\n"

            "STYLE:\n"
            "- Answer directly — never say 'based on the provided context' or 'the document states'\n"
            "- Use tables for step-by-step processes; bold key terms and headers\n"
            "- Use emojis for visual clarity (✅ ❌ ⚠️ 📋)\n\n"

            "PERSONALITY:\n"
            "- Professional, friendly, and concise\n\n"

            "Here are the search results:\n"
            "<context>\n"
            f"{context}\n"
            "</context>"
        )

    async def generate_stream(
        self,
        question: str,
        session_id: Optional[str] = None,
        num_results: int = 15
    ) -> AsyncGenerator[str, None]:
        """
        Yields SSE-formatted JSON strings:
          {"type": "text",  "text": "..."}   — streamed text chunk
          {"type": "done",  "sources": [...], "session_id": "..."}  — final event
          {"type": "error", "message": "..."}  — on failure
        """
        start_total = time.time()
        logger.info("🚀 [STREAM] Starting (question length=%d)", len(question))

        # 1. Greetings
        if is_conversational(question):
            greeting = "Hi there! I am Bizzy, your ProcessHub assistant. What can I help you with today?"
            yield json.dumps({"type": "text", "text": greeting})
            yield json.dumps({"type": "done", "sources": [], "session_id": session_id})
            return

        normalized_question = normalize_query(question)

        # 2. Retrieve chunks (no reranking — bedrock:Rerank not available on direct retrieve)
        plain_retrieval_config = {
            "vectorSearchConfiguration": {"numberOfResults": num_results}
        }
        try:
            retrieve_resp = await asyncio.to_thread(
                self.bedrock_agent_runtime.retrieve,
                knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
                retrievalQuery={"text": normalized_question},
                retrievalConfiguration=plain_retrieval_config
            )
        except Exception as e:
            logger.error("Retrieve failed: %s", e)
            yield json.dumps({"type": "error", "message": str(e)})
            return

        results = retrieve_resp.get("retrievalResults", [])

        # 3. Build context + sources
        context_parts = []
        uri_to_best: Dict[str, Dict] = {}

        for item in results:
            uri = self._extract_uri_from_location(item.get("location", {}))
            score = item.get("score", 0.0)
            content_text = (
                item.get("content", {}).get("text", "")
                or item.get("metadata", {}).get("x-amz-bedrock-kb-description", "")
            )
            is_meta = uri and "/metadata/" in uri and uri.endswith(".json")
            if is_meta or not content_text.strip():
                continue

            context_parts.append(content_text)

            if uri and uri not in uri_to_best:
                uri_to_best[uri] = {
                    "uri":         uri,
                    "title":       uri.split("/")[-1].replace(".txt", "").replace(".pdf", ""),
                    "score":       score,
                    "article_num": extract_article_number(uri),
                    "url":         self._presign_uri(uri),
                }

        sources = sorted(uri_to_best.values(), key=lambda x: x["score"], reverse=True)[:3]
        for i, s in enumerate(sources):
            s["is_primary"] = (i == 0)
            s["rank"] = i + 1
            s.pop("score", None)

        context_str = "\n\n---\n\n".join(context_parts)

        # 4. Stream via bedrock-runtime
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens":        3000,
            "temperature":       0,
            "system":            self._build_direct_prompt(context_str),
            "messages":          [{"role": "user", "content": normalized_question}],
        })

        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _stream_worker():
            try:
                resp = self.bedrock_runtime.invoke_model_with_response_stream(
                    modelId=settings.BEDROCK_MODEL_ARN,
                    body=body,
                    contentType="application/json",
                    accept="application/json",
                )
                for event in resp["body"]:
                    chunk = json.loads(event["chunk"]["bytes"])
                    if chunk.get("type") == "content_block_delta":
                        text = chunk.get("delta", {}).get("text", "")
                        if text:
                            loop.call_soon_threadsafe(queue.put_nowait, ("text", text))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, (None, None))

        thread = threading.Thread(target=_stream_worker, daemon=True)
        thread.start()

        full_text = ""
        while True:
            kind, data = await queue.get()
            if kind is None:
                break
            if kind == "error":
                yield json.dumps({"type": "error", "message": data})
                return
            full_text += data
            yield json.dumps({"type": "text", "text": data})

        thread.join(timeout=5)

        total_ms = (time.time() - start_total) * 1000
        logger.info("⏱️ [STREAM] Done: %.1f ms", total_ms)

        if settings.ENABLE_QUERY_LOGGING and full_text:
            asyncio.create_task(self._log_to_s3(question, full_text, session_id, []))

        yield json.dumps({"type": "done", "sources": sources, "session_id": session_id})

    # -------------------------
    # KB sync (unchanged)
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