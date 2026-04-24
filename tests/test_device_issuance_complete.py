import pytest
from app.services.bedrock_service import BedrockService

@pytest.fixture
def service():
    return BedrockService()

@pytest.mark.asyncio
async def test_device_issuance_has_complete_steps(service):
    """Test: Device issuance returns ALL steps, not partial"""
    response = await service.generate_response(
        question="device issuance process",
        session_id=None
    )
    
    answer = response["answer"]
    
    print("\n" + "="*80)
    print("FULL ANSWER:")
    print("="*80)
    print(answer)
    print("="*80)
    print(f"\nAnswer length: {len(answer)} characters")
    print(f"Sources: {[s['uri'].split('/')[-1] for s in response['sources']]}")
    
    # Count steps mentioned
    step_count = answer.lower().count("step")
    print(f"Number of 'step' mentions: {step_count}")
    
    # Check for key process elements
    has_servicenow = "servicenow" in answer.lower()
    has_form = "form" in answer.lower()
    has_submit = "submit" in answer.lower()
    
    print(f"\nKey elements present:")
    print(f"  - Mentions ServiceNow: {has_servicenow}")
    print(f"  - Mentions form: {has_form}")
    print(f"  - Mentions submit: {has_submit}")
    
    # The test itself
    assert len(answer) > 200, "Answer too short to be complete"
    assert step_count >= 3, f"Expected at least 3 steps, found {step_count}"
