from fastapi import APIRouter, HTTPException, Depends, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import secrets

from app.models.chat import ChatRequest, ChatResponse
from app.services.bedrock_service import BedrockService

router = APIRouter()
bedrock_service = BedrockService()
security = HTTPBasic()

def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    correct_username = secrets.compare_digest(credentials.username, "admin")
    correct_password = secrets.compare_digest(credentials.password, "servicenow345")
    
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
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"Chat Router Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))