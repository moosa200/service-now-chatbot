from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import logging

from app.services.bedrock_service import BedrockService

logger = logging.getLogger(__name__)

router = APIRouter()

bedrock_service = BedrockService()


class ChatRequest(BaseModel):
    question: str
    chat_history: Optional[List[Dict]] = []
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict]
    metadata: Dict


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    try:
        # Pass the session_id from the payload to the service
        result = bedrock_service.generate_response(
            question=payload.question,
            chat_history=payload.chat_history,
            session_id=payload.session_id  # Ensure this is passed
        )
        
        # FastAPI will include the session_id in the 'metadata' of ChatResponse
        return result
    except Exception as e:
        logger.error(f"Chat error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
