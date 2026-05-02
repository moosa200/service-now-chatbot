from fastapi import APIRouter, HTTPException, Depends, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel
import json
import secrets
import logging
from typing import Optional, List, Dict, Any

from app.models.chat import ChatRequest, ChatResponse
from app.services.bedrock_service import BedrockService, is_inappropriate, is_conversational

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


class RetrieveRequest(BaseModel):
    question: str
    num_results: int = 40


class GenerateRequest(BaseModel):
    question: str
    chunks: List[Dict[str, Any]]


@router.post("/retrieve")
async def retrieve_endpoint(
    request: RetrieveRequest,
    username: str = Depends(verify_credentials)
):
    try:
        return await bedrock_service.retrieve_only(
            question=request.question,
            num_results=request.num_results
        )

    except Exception as e:
        logger.error(f"Retrieve Router Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/generate")
async def generate_endpoint(
    request: GenerateRequest,
    username: str = Depends(verify_credentials)
):
    try:
        return await bedrock_service.generate_from_chunks(
            question=request.question,
            chunks=request.chunks
        )

    except Exception as e:
        logger.error(f"Generate Router Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat")
async def chat_endpoint(
    request: ChatRequest,
    username: str = Depends(verify_credentials)
):
    try:
        return await bedrock_service.chat(
            question=request.question,
            session_id=request.session_id
        )

    except Exception as e:
        logger.error(f"Chat Router Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream_endpoint(
    request: ChatRequest,
    username: str = Depends(verify_credentials)
):
    async def generate():
        if is_inappropriate(request.question):
            yield f"data: {json.dumps({'type': 'token', 'text': 'I can only assist with Jazz Business process and product queries. Please ask a work-related question.'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        if is_conversational(request.question):
            yield f"data: {json.dumps({'type': 'token', 'text': 'Hi there! I am Bizzy, your ProcessHub assistant. What can I help you with today?'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return

        try:
            retrieval = await bedrock_service.retrieve_only(question=request.question)
            chunks = retrieval["chunks"]
            answer_scope = retrieval["answer_scope"]
            retrieval_strategy = retrieval.get("retrieval_strategy", "standard")
            sources = bedrock_service._deduplicate_sources(retrieval["sources"])[:3]

            async for token in bedrock_service.stream_from_chunks(
                question=request.question,
                chunks=chunks,
                answer_scope=answer_scope,
                retrieval_strategy=retrieval_strategy,
            ):
                if token:
                    yield f"data: {json.dumps({'type': 'token', 'text': token})}\n\n"

            yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            logger.error("Stream endpoint error: %s", e, exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")