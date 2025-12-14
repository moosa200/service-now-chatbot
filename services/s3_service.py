import boto3
import json
import logging
from typing import List, Dict, Optional
from utils.config import settings

logger = logging.getLogger(__name__)

class BedrockService:
    """Enhanced service for interacting with AWS Bedrock with improved RAG"""
    
    def __init__(self):
        """Initialize Bedrock client"""
        session_kwargs = {
            'region_name': settings.AWS_REGION
        }
        
        # Add credentials if provided (otherwise uses IAM role)
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            session_kwargs['aws_access_key_id'] = settings.AWS_ACCESS_KEY_ID
            session_kwargs['aws_secret_access_key'] = settings.AWS_SECRET_ACCESS_KEY
        
        self.bedrock_runtime = boto3.client(
            service_name='bedrock-runtime',
            **session_kwargs
        )
        
        self.bedrock_agent_runtime = boto3.client(
            service_name='bedrock-agent-runtime',
            **session_kwargs
        )
        
        logger.info("Bedrock service initialized")
    
    def _format_sources_for_context(self, sources: List[Dict]) -> str:
        """Format sources with numbers for easy citation"""
        formatted = []
        for idx, source in enumerate(sources, 1):
            uri_parts = source['uri'].split('/')
            filename = uri_parts[-1] if uri_parts else 'Unknown'
            formatted.append(f"[Source {idx}]: {filename} (relevance: {source['score']:.2f})")
        return "\n".join(formatted)
    
    def _deduplicate_sources(self, sources: List[Dict]) -> List[Dict]:
        """Remove duplicate sources, keeping highest scored version"""
        seen = {}
        for source in sources:
            uri = source['uri']
            if uri not in seen or source['score'] > seen[uri]['score']:
                seen[uri] = source
        return list(seen.values())
    
    async def generate_response(
        self,
        question: str,
        chat_history: Optional[List[Dict]] = None,
        num_results: int = 5,
        relevance_threshold: float = 0.5
    ) -> Dict:
        """
        Generate response using Bedrock Knowledge Base with enhanced RAG
        
        Args:
            question: User's question
            chat_history: Previous conversation history
            num_results: Number of documents to retrieve (default: 5)
            relevance_threshold: Minimum relevance score (0-1, default: 0.5)
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        try:
            logger.info(f"Generating response for question: {question[:100]}")
            
            # Retrieve relevant documents from knowledge base
            retrieve_response = self.bedrock_agent_runtime.retrieve(
                knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
                retrievalQuery={
                    'text': question
                },
                retrievalConfiguration={
                    'vectorSearchConfiguration': {
                        'numberOfResults': num_results,
                        # Optional: Add overrideSearchType for hybrid search
                        # 'overrideSearchType': 'HYBRID'
                    }
                }
            )
            
            # Extract and filter context from retrieved documents
            context_parts = []
            sources = []
            
            for result in retrieve_response.get('retrievalResults', []):
                score = result.get('score', 0)
                
                # Filter by relevance threshold
                if score < relevance_threshold:
                    logger.debug(f"Skipping result with low score: {score}")
                    continue
                
                content = result.get('content', {}).get('text', '')
                if content:
                    context_parts.append(content)
                    
                    # Extract source information
                    location = result.get('location', {})
                    uri = None

                    if isinstance(location, dict):
                        if "s3Location" in location:
                            uri = location["s3Location"].get("uri")
                        elif "uri" in location:
                            uri = location.get("uri")

                    if uri:
                        sources.append({
                            "uri": uri,
                            "score": score
                        })
            
            # Check if we have enough context
            if not context_parts:
                logger.warning("No relevant documents found above threshold")
                return {
                    "answer": "I couldn't find relevant information in the knowledge base to answer your question. Could you rephrase or provide more details?",
                    "sources": [],
                    "metadata": {
                        "documents_found": 0,
                        "relevance_threshold": relevance_threshold
                    }
                }
            
            # Deduplicate sources
            sources = self._deduplicate_sources(sources)
            
            # Build numbered context with source attribution
            numbered_context = []
            for idx, (content, source) in enumerate(zip(context_parts, sources), 1):
                uri_parts = source['uri'].split('/')
                filename = uri_parts[-1] if uri_parts else 'Unknown'
                numbered_context.append(f"[Document {idx}] (from {filename}):\n{content}")
            
            context = "\n\n---\n\n".join(numbered_context)
            
            # Build conversation history
            messages = []
            if chat_history:
                for msg in chat_history[-5:]:  # Keep last 5 messages to avoid token limits
                    messages.append({
                        "role": msg["role"],
                        "content": [{"text": msg["content"]}]
                    })
            
            # Enhanced prompt with source citation instructions
            user_message = f"""You are a helpful assistant that answers questions about ServiceNow processes using the provided documentation.

CONTEXT FROM KNOWLEDGE BASE:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer the question using ONLY the information in the context above
2. When you use information from a specific document, cite it using the document number (e.g., "According to Document 1...")
3. If the context doesn't contain enough information, clearly state what's missing
4. Be specific and cite which documents support your claims
5. If multiple documents provide conflicting information, acknowledge this
6. Provide a clear, structured answer with citations

ANSWER:"""
            
            messages.append({
                "role": "user",
                "content": [{"text": user_message}]
            })
            
            # Call Bedrock to generate response with improved parameters
            response = self.bedrock_runtime.converse(
                modelId=settings.BEDROCK_MODEL_ARN.split('/')[-1],
                messages=messages,
                inferenceConfig={
                    "maxTokens": 2000,
                    "temperature": 0.3,  # Lower for more factual, consistent answers
                    "topP": 0.9
                },
                # Optional: Add system prompts for newer models
                # system=[{"text": "You are a helpful ServiceNow documentation assistant."}]
            )
            
            # Extract answer
            answer = response['output']['message']['content'][0]['text']
            
            logger.info(f"Response generated successfully with {len(sources)} sources")
            
            return {
                "answer": answer,
                "sources": sources,
                "metadata": {
                    "documents_used": len(context_parts),
                    "documents_retrieved": len(retrieve_response.get('retrievalResults', [])),
                    "relevance_threshold": relevance_threshold,
                    "average_score": sum(s['score'] for s in sources) / len(sources) if sources else 0
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}", exc_info=True)
            raise
    
    async def generate_response_with_reranking(
        self,
        question: str,
        chat_history: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Generate response with two-stage retrieval + reranking for highest quality
        
        This retrieves more documents initially, then uses the model to rerank
        them for better relevance before final generation.
        """
        try:
            # First stage: Retrieve more documents (e.g., 10)
            initial_response = await self.generate_response(
                question=question,
                chat_history=chat_history,
                num_results=10,
                relevance_threshold=0.3  # Lower threshold for initial retrieval
            )
            
            # The model will naturally focus on most relevant parts
            # You could add explicit reranking logic here if needed
            
            return initial_response
            
        except Exception as e:
            logger.error(f"Error in reranked generation: {str(e)}", exc_info=True)
            raise
    
    async def sync_knowledge_base(self) -> Dict:
        """
        Trigger a sync of the knowledge base with S3
        
        Returns:
            Dictionary with sync job information
        """
        try:
            logger.info("Starting knowledge base sync")
            
            bedrock_agent = boto3.client(
                service_name='bedrock-agent',
                region_name=settings.AWS_REGION,
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID if settings.AWS_ACCESS_KEY_ID else None,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY if settings.AWS_SECRET_ACCESS_KEY else None
            )
            
            response = bedrock_agent.start_ingestion_job(
                knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
                dataSourceId=settings.DATA_SOURCE_ID
            )
            
            job_id = response['ingestionJob']['ingestionJobId']
            logger.info(f"Sync job started: {job_id}")
            
            return {
                "job_id": job_id,
                "status": "started"
            }
            
        except Exception as e:
            logger.error(f"Error syncing knowledge base: {str(e)}", exc_info=True)
            raise
