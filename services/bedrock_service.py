import boto3
import logging
from typing import List, Dict, Optional
from utils.config import settings

logger = logging.getLogger(__name__)


class BedrockService:
    """
    Production-safe service for AWS Bedrock Knowledge Base + LLM generation
    """

    def __init__(self):
        session_args = {"region_name": settings.AWS_REGION}

        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            session_args.update(
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY
            )

        self.bedrock_runtime = boto3.client(
            "bedrock-runtime", **session_args
        )

        self.bedrock_agent_runtime = boto3.client(
            "bedrock-agent-runtime", **session_args
        )

        logger.info("BedrockService initialized")

    def generate_response(
        self,
        question: str,
        chat_history: Optional[List[Dict]] = None,
        num_results: int = 5,
        relevance_threshold: float = 0.5,
    ) -> Dict:
        """
        1. Retrieve documents from Knowledge Base
        2. Build context
        3. Ask the LLM to answer
        """

        logger.info("Generating response for question")

        # -----------------------------
        # STEP 1: Retrieve documents
        # -----------------------------
        retrieve_response = self.bedrock_agent_runtime.retrieve(
            knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
            retrievalQuery={"text": question},
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": num_results
                }
            },
        )

        documents = []

        for result in retrieve_response.get("retrievalResults", []):
            score = result.get("score", 0)

            if score < relevance_threshold:
                continue

            content_block = result.get("content")
            if not content_block or "text" not in content_block:
                continue

            location = result.get("location", {})
            uri = None

            if isinstance(location, dict):
                if "s3Location" in location:
                    uri = location["s3Location"].get("uri")
                elif "uri" in location:
                    uri = location.get("uri")

            if not uri:
                continue

            documents.append({
                "content": content_block["text"],
                "uri": uri,
                "score": score
            })

        if not documents:
            logger.warning("No relevant documents found")
            return {
                "answer": (
                    "I couldn't find relevant information in the knowledge base. "
                    "Please rephrase your question or provide more details."
                ),
                "sources": [],
                "metadata": {"documents_found": 0}
            }

        # -----------------------------
        # STEP 2: Build context
        # -----------------------------
        context_blocks = []
        for idx, doc in enumerate(documents, start=1):
            filename = doc["uri"].split("/")[-1]
            context_blocks.append(
                f"[Document {idx}] ({filename}):\n{doc['content']}"
            )

        context = "\n\n---\n\n".join(context_blocks)

        # -----------------------------
        # STEP 3: Build messages
        # -----------------------------
        messages = []

        if chat_history:
            for msg in chat_history[-5:]:
                messages.append({
                    "role": msg["role"],
                    "content": [{"text": msg["content"]}]
                })

        user_prompt = f"""
You are a ServiceNow documentation assistant.

Use ONLY the information in the context below.

CONTEXT:
{context}

QUESTION:
{question}

RULES:
- Cite documents as "Document 1", "Document 2", etc.
- If the answer is not in the context, say so clearly.
- Be concise and factual.

ANSWER:
"""

        messages.append({
            "role": "user",
            "content": [{"text": user_prompt}]
        })

        # -----------------------------
        # STEP 4: Call the model
        # -----------------------------
        response = self.bedrock_runtime.converse(
            modelId=settings.BEDROCK_MODEL_ID,
            messages=messages,
            inferenceConfig={
                "maxTokens": 1500,
                "temperature": 0.3,
                "topP": 0.9,
            },
        )

        answer = response["output"]["message"]["content"][0]["text"]

        logger.info("Response generated successfully")

        return {
            "answer": answer,
            "sources": [
                {"uri": d["uri"], "score": d["score"]}
                for d in documents
            ],
            "metadata": {
                "documents_used": len(documents),
                "average_score": sum(d["score"] for d in documents) / len(documents),
            },
        }

    def sync_knowledge_base(self) -> Dict:
        """
        Trigger ingestion job for the knowledge base
        """

        bedrock_agent = boto3.client(
            "bedrock-agent",
            region_name=settings.AWS_REGION,
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID or None,
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY or None,
        )

        response = bedrock_agent.start_ingestion_job(
            knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
            dataSourceId=settings.DATA_SOURCE_ID,
        )

        job_id = response["ingestionJob"]["ingestionJobId"]

        logger.info(f"KB ingestion job started: {job_id}")

        return {"job_id": job_id, "status": "started"}
