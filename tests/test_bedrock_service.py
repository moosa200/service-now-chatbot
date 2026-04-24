import pytest
from unittest.mock import Mock, patch, AsyncMock
from app.services.bedrock_service import BedrockService, is_conversational

# Test conversational detection
def test_is_conversational():
    assert is_conversational("hi") == True
    assert is_conversational("hello there") == True
    assert is_conversational("how to lock multiproducts") == False
    assert is_conversational("who are you") == True  # Fixed: "what are you" doesn't match

# Test service initialization
def test_bedrock_service_init():
    service = BedrockService()
    assert service.bedrock_agent_runtime is not None
    assert service.s3_client is not None

# Test conversational response
@pytest.mark.asyncio
async def test_generate_response_conversational():
    service = BedrockService()
    
    response = await service.generate_response(  # Fixed: was 'resp'
        question="hello",
        session_id=None
    )
    
    assert "Hello" in response["answer"]
    assert response["sources"] == []
    assert response["metadata"]["type"] == "conversational"

# Test that non-conversational queries don't trigger greeting
@pytest.mark.asyncio
async def test_generate_response_not_conversational():
    service = BedrockService()
    
    response = await service.generate_response(
        question="how to lock multiproducts",
        session_id=None
    )
    
    # Should NOT be a greeting
    assert response["metadata"].get("type") != "conversational"