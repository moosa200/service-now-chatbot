import boto3
import asyncio
import time
import json
import logging
import re
from datetime import datetime
from typing import List, Dict, Optional
from botocore.exceptions import ClientError, BotoCoreError
from utils.config import settings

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
    
    # Use word boundary matching instead of substring
    for phrase in conversational_phrases:
        # Use \b for word boundaries to match whole words only
        pattern = r'\b' + re.escape(phrase) + r'\b'
        if re.search(pattern, q):
            logger.info(f"🔍 [CONVERSATIONAL MATCH] '{phrase}' found in '{q}'")
            return True
    
    return False


def extract_article_number(uri: str) -> Optional[str]:
    """Extract KB article number from S3 URI"""
    match = re.search(r'KB\d+', uri)
    return match.group(0) if match else None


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
                **session_kwargs
            )

            self.bedrock_agent = boto3.client(
                "bedrock-agent",
                **session_kwargs
            )

            # ✅ Initialize S3 client for logging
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

    def _detect_product(self, question: str) -> Optional[str]:
        """Detect product context from question for metadata filtering"""
        q = question.lower()
        if any(word in q for word in ["multiproduct", "multi product", "multi-product", "tender", "rfp"]):
            logger.info("🎯 Product detected: multiproducts")
            return "multiproducts"
        elif "quantica" in q:
            logger.info("🎯 Product detected: quantica")
            return "quantica"
        elif any(word in q for word in ["m2m", "iot"]):
            logger.info("🎯 Product detected: m2m")
            return "m2m"
        return None


    # -------------------------
    # Source extraction helpers
    # -------------------------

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

    # -------------------------re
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
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    **{"numberOfResults": num_results},
                    **({"filter": {"equals": {"key": "product", "value": self._detect_product(query)}}}
                    if self._detect_product(query) else {})
                }
            }
        )

        sources = []
        chunks = []
        seen_uris = set()

        for idx, item in enumerate(response.get("retrievalResults", []), start=1):
            uri = self._extract_uri_from_location(item.get("location", {}))
            score = item.get("score", 0.0)
            content_text = item.get("content", {}).get("text", "")
            
            logger.info(f"📊 Chunk {idx}: content_length={len(content_text)}, has_content={bool(content_text)}")
            
            if uri and uri not in seen_uris:
                seen_uris.add(uri)
                
                # Skip metadata JSON files - they're not useful for logging
                is_metadata = "/metadata/" in uri and uri.endswith(".json")
                
                # For UI sources (simple) - include all
                sources.append({
                    "uri": uri,
                    "score": score
                })
                
                # For S3 logging (detailed) - only include actual articles, not metadata
                if not is_metadata:
                    chunks.append({
                        "rank": idx,
                        "uri": uri,
                        "score": round(score, 4),
                        "article_num": extract_article_number(uri),
                        "content": content_text,
                        "content_length": len(content_text)
                    })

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
        """
        Save query interaction to S3 in the format:
        s3://service-now-logs/user_query_logs/YYYY-MM-DD/UUID.json
        """
        if not settings.ENABLE_QUERY_LOGGING:
            return

        try:
            # Generate timestamp and paths
            now = datetime.utcnow()
            timestamp_iso = now.isoformat()
            date_folder = now.strftime("%Y-%m-%d")
            
            # Generate unique filename (timestamp-based)
            file_timestamp = now.strftime("%H-%M-%S-%f")[:-3]  # milliseconds
            filename = f"{file_timestamp}.json"
            
            # S3 key structure: user_query_logs/2026-01-22/09-52-29-180.json
            s3_key = f"{settings.LOG_PREFIX}/{date_folder}/{filename}"
            
            # Build log payload matching your structure
            log_data = {
                "timestamp": timestamp_iso,
                "query": query,
                "session_id": session_id or "no-session",
                "answer_preview": answer[:200] + "..." if len(answer) > 200 else answer,
                "total_chunks": len(chunks),
                "chunks": chunks
            }
            
            # Upload to S3
            await asyncio.to_thread(
                self.s3_client.put_object,
                Bucket=settings.LOG_BUCKET_NAME,
                Key=s3_key,
                Body=json.dumps(log_data, indent=2),
                ContentType="application/json"
            )
            
            logger.info(f"💾 Logged to S3: s3://{settings.LOG_BUCKET_NAME}/{s3_key}")
            
        except Exception as e:
            # Don't fail the request if logging fails
            logger.error(f"❌ Failed to log to S3: {e}", exc_info=True)

    # -------------------------
    # Prompt
    # -------------------------

    def _build_system_prompt(self) -> str:
        return (
            "You are a ServiceNow assistant.\n"
            "Answer clearly, naturally, and directly.\n"
            "Use the retrieved information silently.\n"
            "Do NOT say phrases like 'based on the provided context', "
            "'according to the context', or 'the document states'.\n"
            "Do not mention document numbers, internal fields, or update history.\n"
            "Do not speculate or add information not present in the information.\n"
            "Keep answers concise and focused on the question."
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
            # 1. Handle Greetings (Stateless)
            if is_conversational(question):
                return {
                    "answer": "Hello! 👋 I'm your ServiceNow Assistant. How can I help you today?",
                    "sources": [],
                    "session_id": session_id,
                    "metadata": {"type": "conversational", "session_id": session_id}
                }

            # 2. Build Base Request
            request_params = {
                "input": {"text": question},
                "retrieveAndGenerateConfiguration": {
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseConfiguration": {
                        "knowledgeBaseId": settings.KNOWLEDGE_BASE_ID,
                        "modelArn": settings.BEDROCK_MODEL_ARN,
                        "retrievalConfiguration": {
                            "vectorSearchConfiguration": {
                                **{"numberOfResults": num_results},
                                **({"filter": {"equals": {"key": "product", "value": self._detect_product(question)}}}
                                if self._detect_product(question) else {})
                            }
                        },
                        "generationConfiguration": {
                            "inferenceConfig": {
                                "textInferenceConfig": {
                                    "maxTokens": 3000,
                                    "temperature": 0.1,
                                }
                            },
                            "promptTemplate": {
                                "textPromptTemplate": (
                                    self._build_system_prompt() 
                                    + "\n\nSearch Results:\n$search_results$\n\n"
                                    "User: $query$\n"
                                    "Assistant:"
                                )
                            }
                        }
                    }
                }
            }

            # 3. Session Tracer & Handshaking
            clean_session_id = None
            if session_id and str(session_id).lower() != "null" and str(session_id).strip() != "":
                clean_session_id = session_id

            if clean_session_id:
                request_params["sessionId"] = clean_session_id
                logger.info(f"🔗 [SESSION TRACER] Reusing Session: {clean_session_id}")
            else:
                logger.info("🆕 [SESSION TRACER] Starting FRESH Session")

            # 4. Invoke AWS Bedrock
            response = await asyncio.to_thread(
                self.bedrock_agent_runtime.retrieve_and_generate, 
                **request_params
            )
            
            # 5. Extract answer and session
            answer = response["output"]["text"]
            
            # ✅ FIX: Bedrock only returns sessionId on first call, use fallback for continuations
            aws_session_id = response.get("sessionId") or clean_session_id
            
            logger.info(f"📍 Session ID: {aws_session_id} (from {'Bedrock' if response.get('sessionId') else 'input'})")
            
            # 6. Extract sources and chunks
            sources = []
            chunks = []
            seen_uris = set()
            
            # Try to get citations from Bedrock response
            if "citations" in response:
                for idx, citation in enumerate(response["citations"], start=1):
                    for ref in citation.get("retrievedReferences", []):
                        uri = self._extract_uri_from_location(ref.get("location", {}))
                        if uri and uri not in seen_uris:
                            seen_uris.add(uri)
                            score = ref.get("metadata", {}).get("score", 0.0)
                            content_text = ref.get("content", {}).get("text", "")
                            is_metadata = "/metadata/" in uri and uri.endswith(".json")

                            sources.append({"uri": uri, "score": float(score)})

                            if not is_metadata:
                                chunks.append({
                                    "rank": idx,
                                    "uri": uri,
                                    "score": round(float(score), 4),
                                    "article_num": extract_article_number(uri),
                                    "content": content_text,
                                    "content_length": len(content_text)
                                })

            # 7. Fallback Retrieval (if Bedrock didn't provide citations)
            if not sources:
                logger.info("⚠️ No citations in response, fetching docs manually for UI.")
                sources, chunks = await asyncio.to_thread(
                    self._retrieve_sources_and_chunks, 
                    question, 
                    num_results
                )

            # 7b. Sort by score, tag primary, limit to top 3
            if sources:
                sources = sorted(sources, key=lambda x: x["score"], reverse=True)
                sources = sources[:3]
                for i, source in enumerate(sources):
                    source["is_primary"] = (i == 0)

            if chunks:
                chunks = sorted(chunks, key=lambda x: x["score"], reverse=True)
                chunks = chunks[:3]

            # 8. ✅ Log to S3 (non-blocking)
            if settings.ENABLE_QUERY_LOGGING and chunks:
                asyncio.create_task(
                    self._log_to_s3(question, answer, aws_session_id, chunks)
                )

            # 9. Final Payload for Frontend
            primary_source = next((s for s in sources if s.get("is_primary")), None)

            return {
                "answer": answer,
                "sources": sources,
                "primary_source": primary_source,
                "session_id": aws_session_id,
                "metadata": {
                    "is_follow_up": True if clean_session_id else False,
                    "chunks_logged": len(chunks)
                }
            }

        except Exception as e:
            logger.error(f"Generate Response Error: {e}", exc_info=True)
            raise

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
            "job_id": job["ingestionJobId"],
            "status": job["status"],
            "knowledge_base_id": settings.KNOWLEDGE_BASE_ID,
            "data_source_id": settings.DATA_SOURCE_ID
        }