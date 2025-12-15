import boto3
import time
import random
import json
import logging
from typing import List, Dict, Optional
from botocore.exceptions import ClientError, BotoCoreError
from utils.config import settings

logger = logging.getLogger(__name__)

def is_conversational(question: str) -> bool:
    conversational_phrases = [
        "hi",
        "hello",
        "hey",
        "how are you",
        "how r you",
        "good morning",
        "good afternoon",
        "good evening",
        "who are you",
        "what can you do",
        "help"
    ]

    q = question.lower().strip()
    return any(phrase in q for phrase in conversational_phrases)


class BedrockService:
    """Enhanced service for interacting with AWS Bedrock with improved RAG"""
    
    def __init__(self):
        """Initialize Bedrock clients with proper error handling"""
        try:
            session_kwargs = {
                'region_name': settings.AWS_REGION
            }
            
            # Add credentials if provided (otherwise uses IAM role or default profile)
            if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
                session_kwargs['aws_access_key_id'] = settings.AWS_ACCESS_KEY_ID
                session_kwargs['aws_secret_access_key'] = settings.AWS_SECRET_ACCESS_KEY
                logger.info("Using explicit AWS credentials from environment")
            else:
                logger.info("Using default AWS credential chain (IAM role/profile)")
            
            # Initialize clients
            self.bedrock_runtime = boto3.client(
                service_name='bedrock-runtime',
                **session_kwargs
            )
            
            self.bedrock_agent_runtime = boto3.client(
                service_name='bedrock-agent-runtime',
                **session_kwargs
            )
            
            self.bedrock_agent = boto3.client(
                service_name='bedrock-agent',
                **session_kwargs
            )
            
            # Validate configuration
            self._validate_config()
            
            logger.info(f"Bedrock service initialized (Region: {settings.AWS_REGION})")
            
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock service: {str(e)}")
            raise
    
    def _validate_config(self):
        """Validate required configuration"""
        if not settings.KNOWLEDGE_BASE_ID:
            raise ValueError("KNOWLEDGE_BASE_ID is not configured in environment")
        if not settings.BEDROCK_MODEL_ARN:
            raise ValueError("BEDROCK_MODEL_ARN is not configured in environment")
        
        logger.info(f"Using Knowledge Base: {settings.KNOWLEDGE_BASE_ID}")
        logger.info(f"Using Model: {settings.BEDROCK_MODEL_ARN}")
    
    def _extract_uri_from_location(self, location: Dict) -> Optional[str]:
        """
        Safely extract URI from location dict with multiple fallback strategies
        
        AWS may return location in different formats:
        - {'s3Location': {'uri': 's3://...'}}
        - {'uri': 's3://...'}
        - {'type': 'S3', 's3Location': {...}}
        """
        if not location or not isinstance(location, dict):
            return None
        
        # Strategy 1: Direct s3Location
        if 's3Location' in location:
            s3_loc = location['s3Location']
            if isinstance(s3_loc, dict) and 'uri' in s3_loc:
                return s3_loc['uri']
        
        # Strategy 2: Direct uri
        if 'uri' in location:
            return location['uri']
        
        # Strategy 3: Legacy format with bucket and key
        if 's3' in location:
            s3_info = location['s3']
            if 'bucketName' in s3_info and 'objectKey' in s3_info:
                return f"s3://{s3_info['bucketName']}/{s3_info['objectKey']}"
        
        # Log unexpected format for debugging
        logger.warning(f"Unexpected location format: {location}")
        return None
    
    def _deduplicate_sources(self, sources: List[Dict]) -> List[Dict]:
        """Remove duplicate sources, keeping highest scored version"""
        seen = {}
        for source in sources:
            uri = source['uri']
            if uri not in seen or source['score'] > seen[uri]['score']:
                seen[uri] = source
        return list(seen.values())
    
    def generate_response(
        self,
        question: str,
        chat_history: Optional[List[Dict]] = None,
        num_results: int = 5,
        relevance_threshold: float = 0.5
    ) -> Dict:
        """
        Generate response using Bedrock Knowledge Base with enhanced RAG
        
        NOTE: This is a SYNCHRONOUS method (boto3 is not async)
        
        Args:
            question: User's question
            chat_history: Previous conversation history
            num_results: Number of documents to retrieve (default: 5)
            relevance_threshold: Minimum relevance score (0-1, default: 0.5)
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        try:
            logger.info(f"Generating response for question: {question[:100]}...")

            if is_conversational(question):
                return {
                    "answer": (
                        "I'm doing well, thanks for asking 😊 "
                        "I'm here to help with ServiceNow procedures, complaints, "
                        "and escalation processes. Just ask whenever you're ready."
                    ),
                    "sources": [],
                    "metadata": {
                        "type": "conversation"
                    }
            }
            
            # STEP 1: Retrieve relevant documents
            try:
                retrieve_response = self.bedrock_agent_runtime.retrieve(
                    knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
                    retrievalQuery={'text': question},
                    retrievalConfiguration={
                        'vectorSearchConfiguration': {
                            'numberOfResults': num_results
                        }
                    }
                )
            except ClientError as e:
                error_code = e.response['Error']['Code']
                logger.error(f"Bedrock retrieve failed ({error_code}): {str(e)}")
                
                if error_code == 'ResourceNotFoundException':
                    raise ValueError(f"Knowledge Base '{settings.KNOWLEDGE_BASE_ID}' not found")
                elif error_code == 'AccessDeniedException':
                    raise PermissionError("Access denied to Bedrock Knowledge Base. Check IAM permissions.")
                else:
                    raise
            
            # STEP 2: Extract and filter context
            context_parts = []
            sources = []
            
            retrieval_results = retrieve_response.get('retrievalResults', [])
            logger.info(f"Retrieved {len(retrieval_results)} results from knowledge base")
            
            for result in retrieval_results:
                score = result.get('score', 0)
                
                # Filter by relevance threshold
                if score < relevance_threshold:
                    logger.debug(f"Skipping result with low score: {score:.3f}")
                    continue
                
                # Extract content
                content = result.get('content', {}).get('text', '')
                if not content:
                    logger.warning("Empty content in retrieval result")
                    continue
                
                context_parts.append(content)
                
                # Extract source URI
                location = result.get('location', {})
                uri = self._extract_uri_from_location(location)
                
                if uri:
                    sources.append({'uri': uri, 'score': score})
                    logger.debug(f"Added source: {uri} (score: {score:.3f})")
                else:
                    logger.warning(f"Could not extract URI from location: {location}")
            
            # STEP 3: Check if we have enough context
            if not context_parts:
                logger.warning(f"No relevant documents found above threshold {relevance_threshold}")
                return {
                    "answer": "I couldn't find relevant information in the knowledge base to answer your question. Could you rephrase or provide more details?",
                    "sources": [],
                    "metadata": {
                        "documents_found": 0,
                        "documents_retrieved": len(retrieval_results),
                        "relevance_threshold": relevance_threshold
                    }
                }
            
            # Deduplicate sources
            sources = self._deduplicate_sources(sources)
            logger.info(f"Using {len(sources)} unique sources after deduplication")
            
            # STEP 4: Build context with source attribution
            numbered_context = []
            for idx, (content, source) in enumerate(zip(context_parts, sources), 1):
                filename = source['uri'].split('/')[-1] if source['uri'] else 'Unknown'
                numbered_context.append(f"[Document {idx}] (from {filename}):\n{content}")
            
            context = "\n\n---\n\n".join(numbered_context)
            
            # STEP 5: Build conversation messages
            messages = []
            if chat_history:
                for msg in chat_history[-5:]:  # Keep last 5 to avoid token limits
                    messages.append({
                        "role": msg["role"],
                        "content": [{"text": msg["content"]}]
                    })
            
            # Enhanced prompt with citation instructions
            user_message = f"""You are a helpful assistant answering questions about ServiceNow processes.

CONTEXT FROM KNOWLEDGE BASE:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer using ONLY the information in the context above.
2. Cite specific documents when using information (e.g., "According to Document 1...")
3. If context lacks information, clearly state what's missing
4. Be specific and cite which documents support your claims
5. If documents conflict, acknowledge this
6. Provide a clear, structured answer with citations

ANSWER:"""
            
            messages.append({
                "role": "user",
                "content": [{"text": user_message}]
            })
            
            # STEP 6: Generate response with Claude
            max_retries = 3
            response = None

            for attempt in range(max_retries):
                try:
                    response = self.bedrock_runtime.converse(
                        modelId=settings.BEDROCK_MODEL_ARN,  # FULL ARN
                        messages=messages,
                        inferenceConfig={
                            "maxTokens": 1200,
                            "temperature": 0.3,
                            "topP": 0.9
                        }
                    )
                    break  # success

                except ClientError as e:
                    error_code = e.response["Error"]["Code"]

                    if error_code == "ThrottlingException" and attempt < max_retries - 1:
                        wait_time = (2 ** attempt) + random.uniform(0.1, 0.5)
                        logger.warning(
                            f"Bedrock throttled. Retrying in {wait_time:.2f}s..."
                        )
                        time.sleep(wait_time)
                    else:
                        raise RuntimeError(
                            f"Bedrock error ({error_code}): {str(e)}"
                        )

            if response is None:
                raise RuntimeError("Failed to get response from Bedrock after retries")

            # STEP 7: Extract answer
            answer = response["output"]["message"]["content"][0]["text"]

            logger.info(f"Response generated successfully with {len(sources)} sources")

            return {
                "answer": answer,
                "sources": sources,
                "metadata": {
                    "documents_used": len(context_parts),
                    "documents_retrieved": len(retrieval_results),
                    "relevance_threshold": relevance_threshold,
                    "average_score": (
                        sum(s["score"] for s in sources) / len(sources)
                        if sources else 0
                    )
                }
            }
            
        except (ClientError, BotoCoreError) as e:
            logger.error(f"AWS error in generate_response: {str(e)}", exc_info=True)
            raise RuntimeError(f"AWS service error: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error in generate_response: {str(e)}", exc_info=True)
            raise
    
    def sync_knowledge_base(self) -> Dict:
        """
        Trigger a sync of the knowledge base with S3
        
        NOTE: This is a SYNCHRONOUS method
        
        Returns:
            Dictionary with sync job information
        """
        try:
            logger.info("Starting knowledge base sync")
            
            if not settings.DATA_SOURCE_ID:
                raise ValueError("DATA_SOURCE_ID is not configured")
            
            response = self.bedrock_agent.start_ingestion_job(
                knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
                dataSourceId=settings.DATA_SOURCE_ID
            )
            
            job_id = response['ingestionJob']['ingestionJobId']
            status = response['ingestionJob']['status']
            
            logger.info(f"Sync job started: {job_id} (status: {status})")
            
            return {
                "job_id": job_id,
                "status": status,
                "knowledge_base_id": settings.KNOWLEDGE_BASE_ID,
                "data_source_id": settings.DATA_SOURCE_ID
            }
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            logger.error(f"Failed to start sync ({error_code}): {str(e)}")
            
            if error_code == 'ResourceNotFoundException':
                raise ValueError("Knowledge Base or Data Source not found")
            elif error_code == 'ConflictException':
                raise RuntimeError("A sync job is already in progress")
            else:
                raise
        except Exception as e:
            logger.error(f"Error syncing knowledge base: {str(e)}", exc_info=True)
            raise