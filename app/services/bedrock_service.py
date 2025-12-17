import boto3
import asyncio
import time
import random
import logging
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
    return any(p in q for p in conversational_phrases)


# -----------------------------
# Bedrock Service
# -----------------------------

class BedrockService:
    """
    Bedrock Knowledge Base service that mirrors KB Test UI behavior:
    - Topic-aware follow-ups
    - Query rewriting
    - Retrieve for sources
    - RetrieveAndGenerate for answers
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

            self._validate_config()
            logger.info("Bedrock service initialized")

        except Exception as e:
            logger.error("Failed to initialize Bedrock service", exc_info=True)
            raise

    def _validate_config(self):
        if not settings.KNOWLEDGE_BASE_ID:
            raise ValueError("KNOWLEDGE_BASE_ID not configured")
        if not settings.BEDROCK_MODEL_ARN:
            raise ValueError("BEDROCK_MODEL_ARN not configured")

    # -------------------------
    # Topic & Follow-up logic
    # -------------------------

    def _is_implicit_followup(self, question: str) -> bool:
        pronouns = {
            "it", "this", "that", "they", "one",
            "them", "these", "those"
        }
        tokens = set(question.lower().split())
        return bool(tokens & pronouns)

    def _extract_topic(self, chat_history: List[Dict]) -> Optional[str]:
        """
        Extract last concrete topic from conversation
        """
        for msg in reversed(chat_history or []):
            text = msg.get("content", "").lower()

            if "esim" in text:
                return "eSIM from Jazz"
            if "sim" in text:
                return "SIM from Jazz"
            if "raast" in text:
                return "Raast service"

        return None

    def _expand_question(
        self,
        question: str,
        chat_history: Optional[List[Dict]]
    ) -> str:
        """
        Mirrors KB Test UI query rewriting
        """
        if not chat_history:
            return question

        if not self._is_implicit_followup(question):
            return question

        topic = self._extract_topic(chat_history)
        if not topic:
            return question

        return f"{question} for {topic}"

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

    # -------------------------
    # Retrieve API (sources)
    # -------------------------

    def _retrieve_sources(
        self,
        query: str,
        num_results: int
    ) -> List[Dict]:

        response = self.bedrock_agent_runtime.retrieve(
            knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
            retrievalQuery={"text": query},
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": num_results
                }
            }
        )

        sources = []
        seen = set()

        for item in response.get("retrievalResults", []):
            uri = self._extract_uri_from_location(item.get("location", {}))
            if uri and uri not in seen:
                seen.add(uri)
                sources.append({
                    "uri": uri,
                    "score": item.get("score", 0.0)
                })

        return sources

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
        chat_history: Optional[List[Dict]] = None,
        session_id: Optional[str] = None,
        num_results: int = 5
    ) -> Dict:
        try:
            # 1. Handle Greetings (Stateless)
            if is_conversational(question):
                return {
                    "answer": "Hello! 👋 I'm your ServiceNow Assistant. How can I help you today?",
                    "sources": [],
                    "metadata": {"type": "conversational", "session_id": session_id}
                }

            # 2. Build Base Request
            request_params = {
                "input": {"text": question}, # Send raw question (let AWS handle context)
                "retrieveAndGenerateConfiguration": {
                    "type": "KNOWLEDGE_BASE",
                    "knowledgeBaseConfiguration": {
                        "knowledgeBaseId": settings.KNOWLEDGE_BASE_ID,
                        "modelArn": settings.BEDROCK_MODEL_ARN,
                        "retrievalConfiguration": {
                            "vectorSearchConfiguration": {
                                "numberOfResults": num_results
                            }
                        },
                        "generationConfiguration": {
                            "inferenceConfig": {
                                "textInferenceConfig": {
                                    "maxTokens": 600,
                                    "temperature": 0.1, # Lower temp for more factual memory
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
            # Handles cases where frontend sends "null" as a string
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
            
            # 5. Extract results
            answer = response["output"]["text"]
            aws_session_id = response.get("sessionId")
            sources = []
            seen_uris = set()
            
            # Parse citations if AWS provided them
            if "citations" in response:
                for citation in response["citations"]:
                    for ref in citation.get("retrievedReferences", []):
                        uri = self._extract_uri_from_location(ref.get("location", {}))
                        if uri and uri not in seen_uris:
                            seen_uris.add(uri)
                            # Fallback score if not provided
                            score = ref.get("metadata", {}).get("score") or 0.0
                            sources.append({"uri": uri, "score": float(score)})

            # 6. Fallback Retrieval (Crucial for UI 'Source' boxes)
            if not sources:
                logger.info("⚠️ No citations in response, fetching docs manually for UI.")
                # Also wrap this since _retrieve_sources uses boto3
                sources = await asyncio.to_thread(self._retrieve_sources, question, num_results)

            # 7. Final Payload for Frontend
            return {
                "answer": answer,
                "sources": sources,
                "session_id": aws_session_id,  # Move this to the top level
                "metadata": {                  # Keep other meta here if you want
                    "is_follow_up": True if session_id else False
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
