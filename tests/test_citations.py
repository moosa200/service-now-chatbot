import pytest
from unittest.mock import patch
from app.services.bedrock_service import BedrockService

"""
Citation Tests (Fast) - 3 tests, one Bedrock call each
Run with: pytest tests/test_citations_fast.py -v
"""

@pytest.fixture
def service():
    return BedrockService()


@pytest.mark.asyncio
async def test_citations_working(service):
    """Bedrock must return citations — fallback sources must not appear"""
    response = await service.generate_response(
        question="device issuance process",
        session_id=None
    )

    assert len(response["sources"]) > 0, "No sources returned"

    source_uris = [s["uri"] for s in response["sources"]]
    fallback_indicators = ["SAMSUNG Knox", "Complaint Management", "Jazz e Sell"]

    used_fallback = any(
        any(ind in uri for ind in fallback_indicators)
        for uri in source_uris
    )

    assert not used_fallback, (
        f"Fallback sources detected — citations not working.\n"
        f"Sources: {source_uris}"
    )


@pytest.mark.asyncio
async def test_sources_relevant(service):
    """Sources must be topically related to the query"""
    response = await service.generate_response(
        question="device issuance process",
        session_id=None
    )

    source_uris = [s["uri"] for s in response["sources"]]
    has_relevant = any(
        any(kw in uri for kw in ["device", "Device", "TKT-010", "TKT-320"])
        for uri in source_uris
    )

    assert has_relevant, (
        f"Sources not relevant to query.\n"
        f"Sources: {source_uris}"
    )


@pytest.mark.asyncio
async def test_no_fallback(service):
    """_retrieve_sources_and_chunks must NOT be called"""
    with patch.object(
        service,
        '_retrieve_sources_and_chunks',
        wraps=service._retrieve_sources_and_chunks
    ) as mock_fallback:

        await service.generate_response(
            question="device issuance process",
            session_id=None
        )

        assert not mock_fallback.called, (
            "Fallback _retrieve_sources_and_chunks was called — "
            "citations not returned by Bedrock"
        )