from fastapi import APIRouter, HTTPException
# Use absolute imports
from app.models.chat import ChatRequest, ChatResponse
from app.services.bedrock_service import BedrockService

router = APIRouter()
bedrock_service = BedrockService()

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # 1. We MUST 'await' the async service call
        response = await bedrock_service.generate_response(
            question=request.question,
            chat_history=request.chat_history,
            session_id=request.session_id
        )
        
        # 2. Return the dictionary (FastAPI handles the Pydantic conversion)
        return response
        
    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"Chat Router Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))