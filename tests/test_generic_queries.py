import pytest
from app.services.bedrock_service import BedrockService

"""
Generic Query Tests - Tests queries without product-specific context
Example: "device issuance process" (no mention of GSM, M2M, Fixed, etc.)
"""

@pytest.fixture
def service():
    """Shared service instance"""
    return BedrockService()


@pytest.mark.asyncio
async def test_device_issuance_process(service):
    """Test: 'device issuance process' returns relevant article"""
    response = await service.generate_response(
        question="device issuance process",
        session_id=None
    )
    
    # Should return sources
    assert len(response["sources"]) > 0, "No sources returned"
    
    # Should have device issuance article (TKT-320 or TKT-010)
    source_uris = [s["uri"] for s in response["sources"]]
    has_device_doc = any("TKT-320" in uri or "TKT-010" in uri or "Device" in uri for uri in source_uris)
    
    assert has_device_doc, f"Expected device issuance article, got: {source_uris}"
    
    # Answer should mention device/issuance
    answer_lower = response["answer"].lower()
    assert "device" in answer_lower or "issuance" in answer_lower, \
        f"Answer doesn't mention device issuance: {response['answer'][:200]}"
    
    # Should have structured steps
    has_structure = any([
        "step" in answer_lower,
        "##" in response["answer"],
        "1." in response["answer"],
        "process" in answer_lower
    ])
    
    assert has_structure, f"Answer lacks structure: {response['answer'][:300]}"


@pytest.mark.asyncio
async def test_generic_query_credit_policy(service):
    """Test: Generic 'credit policy' query"""
    response = await service.generate_response(
        question="credit policy",
        session_id=None
    )
    
    assert len(response["sources"]) > 0, "No sources returned"
    assert len(response["answer"]) > 100, "Answer too short"
    assert "credit" in response["answer"].lower(), "Answer doesn't mention credit"


@pytest.mark.asyncio
async def test_generic_query_escalation_matrix(service):
    """Test: Generic 'escalation matrix' query"""
    response = await service.generate_response(
        question="escalation matrix",
        session_id=None
    )
    
    assert len(response["sources"]) > 0, "No sources returned"
    assert "escalation" in response["answer"].lower(), "Answer doesn't mention escalation"


@pytest.mark.asyncio
async def test_generic_query_payment_posting(service):
    """Test: Generic 'payment posting' query"""
    response = await service.generate_response(
        question="payment posting",
        session_id=None
    )
    
    assert len(response["sources"]) > 0, "No sources returned"
    assert "payment" in response["answer"].lower(), "Answer doesn't mention payment"


@pytest.mark.asyncio
async def test_generic_queries_not_fallback(service):
    """Test: Generic queries don't return 'I don't have info' responses"""
    generic_queries = [
        "device issuance process",
        "credit policy",
        "escalation matrix",
    ]
    
    for query in generic_queries:
        response = await service.generate_response(
            question=query,
            session_id=None
        )
        
        # Should NOT be generic fallback
        assert "i don't have specific information" not in response["answer"].lower(), \
            f"Got fallback for '{query}': {response['answer'][:200]}"
        
        # Should have actual content
        assert len(response["answer"]) > 100, f"Answer too short for '{query}'"