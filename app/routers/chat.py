from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging
from app.services.bedrock_service import BedrockService
from app.services.s3_service import S3Service


logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize services
bedrock_service = BedrockService()
s3_service = S3Service()

class Message(BaseModel):
    """Chat message model"""
    role: str = Field(..., description="Role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")

class ChatRequest(BaseModel):
    """Chat request model"""
    question: str = Field(..., description="User's question", min_length=1)
    chat_history: List[Message] = Field(default=[], description="Previous conversation history")
    session_id: Optional[str] = Field(None, description="Session ID for tracking")

class SimpleSource(BaseModel):
    """Simplified source model - just filename and URI"""
    uri: str = Field(..., description="Document URI (S3 path)")
    filename: str = Field(..., description="Document filename")

class ChatResponse(BaseModel):
    """Simplified chat response - no scores or metadata"""
    answer: str = Field(..., description="AI-generated answer")
    sources: List[Dict[str, str]] = Field(default=[], description="Source documents")
    session_id: Optional[str] = Field(None, description="Session ID")

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process a chat message and return AI-generated response
    
    - **question**: User's question about ServiceNow processes
    - **chat_history**: Previous messages in the conversation
    - **session_id**: Optional session identifier
    
    Returns answer with clean source list (no scores)
    """
    try:
        logger.info(f"Processing chat request: {request.question[:50]}...")
        
        # Convert chat history to dict format
        chat_history_dict = [msg.dict() for msg in request.chat_history]
        
        # Get response from Bedrock - NOTE: bedrock_service methods are NOT async
        # So we don't use await here
        response = bedrock_service.generate_response(
            question=request.question,
            chat_history=chat_history_dict
        )
        
        # Extract sources and simplify (remove scores)
        sources = response.get("sources", [])
        
        # Create clean source list - just URI and filename
        simplified_sources = []
        for source in sources:
            uri = source.get("uri", "")
            filename = uri.split('/')[-1] if uri else "Unknown"
            # Remove .txt extension and 'enriched/' prefix
            filename = filename.replace('.txt', '').replace('enriched/', '')
            
            simplified_sources.append({
                "uri": uri,
                "filename": filename
            })
        
        # Log for internal tracking (not sent to client)
        metadata = response.get("metadata", {})
        logger.info(
            f"Response generated: {len(simplified_sources)} sources "
            f"(internal avg score: {metadata.get('average_score', 0):.2f})"
        )
        
        return ChatResponse(
            answer=response["answer"],
            sources=simplified_sources,
            session_id=request.session_id
        )
        
    except Exception as e:
        logger.error(f"Error processing chat request: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing request: {str(e)}"
        )

@router.get("/documents")
async def list_documents():
    """
    List all documents in the S3 bucket
    """
    try:
        # S3 service methods are also NOT async
        documents = s3_service.list_documents()
        return {
            "documents": documents,
            "count": len(documents)
        }
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error listing documents: {str(e)}"
        )

@router.post("/sync")
async def sync_knowledge_base():
    """
    Trigger a sync of the Bedrock Knowledge Base with S3
    
    This should be called after uploading new documents to S3
    """
    try:
        logger.info("Triggering knowledge base sync")
        # Bedrock service methods are NOT async
        result = bedrock_service.sync_knowledge_base()
        return result
    except Exception as e:
        logger.error(f"Error syncing knowledge base: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error syncing knowledge base: {str(e)}"
        )

@router.get("/health")
async def health():
    """
    Health check for chat router
    """
    return {
        "status": "healthy",
        "service": "chat-router"
    }