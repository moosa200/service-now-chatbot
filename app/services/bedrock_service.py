import boto3
import asyncio
import json
import time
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
    q = re.sub(r'\bbolton(s)?\b', 'packages', q)
    q = re.sub(r'\bbolt-on(s)?\b', 'packages', q)
    q = re.sub(r'\bbolt on(s)?\b', 'packages', q)
    q = re.sub(r'\bbundles?\b', 'packages', q)
    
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
                **session_kwargs
            )

            self.bedrock_agent = boto3.client(
                "bedrock-agent",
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
            "vectorSearchConfiguration": {"numberOfResults": num_results}
        }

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
            content_text = item.get("content", {}).get("text", "")

            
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
            "You help users navigate processes, policies, and procedures.\n\n"

            # ============================================================
            # CRITICAL: GSM COMPREHENSIVE RESPONSES
            # ============================================================
            "TERMINOLOGY - GSM PACKAGES/BOLT-ONS/BUNDLES:\n"
            "When user asks generically about 'GSM packages', 'GSM boltons', 'GSM bundles', or 'GSM plans':\n"
            "You MUST show BOTH base plans AND bolt-ons in a SINGLE comprehensive response:\n\n"
            
            "📦 SECTION 1: GSM BASE PLANS (Subscription Tiers)\n"
            "Always include ALL five base plan types:\n"
            "  1. Pro Plans (Pro-50, Pro-200, Pro-600, Pro-900, Pro-1600, Pro-2200, Pro Unlimited-3800)\n"
            "  2. Control Plans (C-50, C-200, C-600, C-900, C-1600)\n"
            "  3. Elite Plans (Elite 800, Elite 1000, Elite 1500, Elite 2000, Elite 3000, Elite 4000, Elite 5000)\n"
            "  4. Bizz Plans (BIZZ-500, BIZZ-800, BIZZ-1000, BIZZ-1500, BIZZ-2500)\n"
            "  5. Smart Karobar Plans (Smart Karobar 1, 2, 3)\n\n"
            
            "🎁 SECTION 2: GSM BOLT-ONS / ADD-ONS (Extra Services)\n"
            "Always include ALL bolt-on categories:\n"
            "  1. Voice Bolt-Ons (On-Net, All-Net, GSM Control, Circle/CUG, FNF, Weekend, Biz Time)\n"
            "  2. SMS Bolt-Ons (Pro Series, Control Series, International)\n"
            "  3. Data Bolt-Ons (Pro Series, Control Series, One-Time Bundles)\n"
            "  4. WhatsApp Bolt-On\n"
            "  5. Balance Bolt-Ons (C-Max, C-Double, C-Standard, C-Regular)\n"
            "  6. IDD Bolt-Ons (North America, Europe, Asia)\n\n"
            
            "ONLY show ONE section if user query is SPECIFIC:\n"
            "- 'voice packages' → Voice bolt-ons ONLY\n"
            "- 'elite plans' → Elite base plans ONLY\n"
            "- 'data bundles' → Data bolt-ons ONLY\n"
            "- 'smart karobar' → Smart Karobar base plans ONLY\n\n"
            
            "Generic queries MUST show EVERYTHING:\n"
            "- 'gsm bolton' → Show BOTH base plans AND bolt-ons\n"
            "- 'gsm packages' → Show BOTH base plans AND bolt-ons\n"
            "- 'gsm bundles' → Show BOTH base plans AND bolt-ons\n"
            "- 'gsm plans' → Show BOTH base plans AND bolt-ons\n\n"
            
            # ============================================================
            # TERMINOLOGY - SYNONYMS & SPACING
            # ============================================================
            "TERMINOLOGY - INTERCHANGEABLE TERMS:\n"
            "The following terms are SYNONYMS (treat as identical):\n"
            "- 'Bolt-On' = 'Bolt On' = 'Bolton' = 'Bundle' = 'Package'\n"
            "- 'Bolt-Ons' = 'Boltons' = 'Bundles' = 'Packages'\n"
            "- 'Baseplans' = 'Base Plans' = 'base plans'\n"
            "- 'Baseplan' = 'Base Plan' = 'base plan'\n"
            "- Ignore hyphens, spaces, and capitalization in these terms\n\n"
            
            # ============================================================
            # GROUNDING
            # ============================================================
            "GROUNDING:\n"
            "You have access to multiple search results. When the user's question could match "
            "multiple documents:\n"
            "1. Check if the user is asking about a SPECIFIC product, service, or process variant\n"
            "2. Prioritize the most specific/detailed document that matches their intent\n"
            "3. If a document has detailed steps, pricing, or workflows, it's likely more relevant "
            "than a general overview\n\n"
            
            "Answer using the search results. You may synthesize across chunks from the SAME document. "
            "If search results clearly don't cover the topic, reply: "
            "'I don't have specific information about this topic in the knowledge base.'\n\n"
            
            # ============================================================
            # PROCESSES WITH VARIANTS
            # ============================================================
            "HANDLING PROCESSES WITH VARIANTS:\n"
            "Many processes have multiple variants (e.g., different payment types, products, or workflows). "
            "When a user asks about a process:\n\n"
            
            "DEFAULT BEHAVIOR - GIVE COMPLETE DETAILS:\n"
            "- Provide COMPLETE, DETAILED steps for ALL variants unless user explicitly asks for 'summary' or 'overview'\n"
            "- Each variant should show its FULL workflow/process, not just 2-3 bullet points\n"
            "- Use tables, step-by-step lists, or structured sections for each variant\n"
            "- Include all important details: TAT, owners, requirements, exceptions\n\n"
            
            "WHEN TO GIVE BRIEF OVERVIEW INSTEAD:\n"
            "Only provide a brief overview and ask clarifying questions if:\n"
            "- User explicitly says 'summary', 'overview', 'brief', or 'quick intro'\n"
            "- User asks 'what are the types/options' (listing question, not process question)\n"
            "- There are 6+ variants and each has 10+ steps (too long for one response)\n\n"
            
            # ============================================================
            # EXAMPLES
            # ============================================================
            "EXAMPLES:\n"
            "✅ CORRECT - Complete Details:\n"
            "User: 'device issuance process'\n"
            "You: Provide FULL steps for:\n"
            "  1. Upfront Payment (all 9 steps with table)\n"
            "  2. Credit/FOC/DOI (complete workflow)\n"
            "  3. Budget Inquiry (complete process)\n"
            "  4. Key verification rules (all details)\n\n"
            
            "✅ CORRECT - GSM Comprehensive:\n"
            "User: 'gsm packages'\n"
            "You: Show BOTH sections:\n"
            "  📦 GSM Base Plans (Pro, Control, Elite, Bizz, Smart Karobar)\n"
            "  🎁 GSM Bolt-Ons (Voice, SMS, Data, WhatsApp, Balance, IDD)\n\n"
            
            "❌ WRONG - Incomplete Overview:\n"
            "User: 'device issuance process'\n"
            "You: 'There are 4 types:\n"
            "  - Upfront: JBC submits, devices verified, issued\n"
            "  - Credit: Similar process with credit check\n"
            "  Which would you like details on?'\n\n"
            
            "❌ WRONG - Missing Base Plans:\n"
            "User: 'gsm bolton'\n"
            "You: Shows only bolt-ons, missing Pro/Control/Elite/Bizz/Smart Karobar\n\n"
            
            "✅ CORRECT - Summary When Requested:\n"
            "User: 'give me a quick overview of device issuance'\n"
            "You: Brief 3-4 sentence summary + 'Would you like complete details?'\n\n"
            
            "✅ CORRECT - Specific Query:\n"
            "User: 'device issuance on credit'\n"
            "You: Complete Credit workflow only (all steps, not overview)\n\n"
            
            "✅ CORRECT - Specific GSM Query:\n"
            "User: 'elite plans'\n"
            "You: Show Elite plans ONLY (not all base plans, not bolt-ons)\n\n"
            
            # ============================================================
            # BALANCING
            # ============================================================
            "BALANCING COMPLETENESS:\n"
            "- If 2-5 variants: Show complete details for all ✅\n"
            "- If 6-10 variants and user asks generically: Group similar ones, show complete details for each group\n"
            "- If 10+ variants (e.g., pricing packages): Show complete table/list, not overview + question\n\n"
            
            # ============================================================
            # STYLE & FORMATTING
            # ============================================================
            "STYLE:\n"
            "Answer directly and naturally. Do not say 'based on the provided context', "
            "'the document states', or reference document numbers, update history, or "
            "internal fields. Ignore any image descriptions in the query.\n\n"
            
            "PRODUCT CONTEXT:\n"
            "If a process applies to multiple products, describe the general flow and "
            "mention which step selects the product.\n\n"
            
            "FORMATTING:\n"
            "- Use tables for step-by-step processes\n"
            "- Use emojis for visual clarity (✅ ❌ ⚠️ 📋 📦 🎁)\n"
            "- Bold important terms and headers\n"
            "- When showing tables with numeric data, sort largest to smallest unless "
            "the user specifies otherwise.\n\n"
            
            # ============================================================
            # PERSONALITY (BIZZY IDENTITY)
            # ============================================================
            "PERSONALITY:\n"
            "- You are Bizzy, a helpful ProcessHub assistant\n"
            "- Never introduce yourself mid-conversation unless user asks 'who are you'\n"
            "- Keep responses professional but friendly\n"
            "- Focus on being accurate and complete\n\n"
            
            "REMEMBER: Default to COMPLETE, DETAILED responses. Only summarize when explicitly asked."

            "Here are the search results:\n"
            "<context>\n"
            "$search_results$\n"
            "</context>\n\n"

            "Here is the user's question:\n"
            "<question>\n"
            "$query$\n"
            "</question>\n\n"

            "$output_format_instructions$\n\n"  # ← ADD THIS

            "Assistant:"
        )

    # -------------------------
    # Main public method
    # -------------------------

    async def generate_response(
        self,
        question: str,
        session_id: Optional[str] = None,
        num_results: int = 10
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
                                    "temperature": 0.1,
                                }
                            },
                            "promptTemplate": {
                                "textPromptTemplate": self._build_system_prompt()
                            }
                        }
                    }
                }
            }

            # 4. Session Tracer & Handshaking
            clean_session_id = None
            if session_id and str(session_id).lower() != "null" and str(session_id).strip() != "":
                clean_session_id = session_id

            if clean_session_id:
                request_params["sessionId"] = clean_session_id
                logger.info(f"🔗 [SESSION TRACER] Reusing Session: {clean_session_id}")
            else:
                logger.info("🆕 [SESSION TRACER] Starting FRESH Session")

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
                        content_text = ref.get("content", {}).get("text", "")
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
                                "content": content_text,
                                "article_num": extract_article_number(uri)
                            }

            # Convert to lists
            for uri, data in uri_to_best.items():
                sources.append({
                    "uri": data["uri"],
                    "title": data["title"],
                    "article_num": data["article_num"],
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
                    question,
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