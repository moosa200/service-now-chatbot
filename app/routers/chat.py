from fastapi import APIRouter, HTTPException, Depends, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import secrets
import json
import logging

from app.models.chat import ChatRequest, ChatResponse
from app.services.bedrock_service import BedrockService

logger = logging.getLogger(__name__)

router = APIRouter()
bedrock_service = BedrockService()
security = HTTPBasic()

def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    correct_username = secrets.compare_digest(credentials.username, "servicenow")
    correct_password = secrets.compare_digest(credentials.password, "ser")
    
    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    username: str = Depends(verify_credentials)
):
    try:
        response = await bedrock_service.generate_response(
            question=request.question,
            session_id=request.session_id
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Chat Router Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream_endpoint(
    request: ChatRequest,
    username: str = Depends(verify_credentials)
):
    async def event_generator():
        try:
            async for chunk in bedrock_service.generate_stream(
                question=request.question,
                session_id=request.session_id
            ):
                yield f"data: {chunk}\n\n"
        except Exception as e:
            logger.error(f"Stream error: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )