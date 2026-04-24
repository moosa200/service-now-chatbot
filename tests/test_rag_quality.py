@pytest.mark.asyncio
async def test_citations_without_custom_prompt(service):
    """Verify Bedrock returns citations when no custom prompt is set"""
    
    # Temporarily remove promptTemplate from the request
    original_build = service._build_system_prompt
    
    request_params = {
        "input": {"text": "device issuance process"},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": settings.KNOWLEDGE_BASE_ID,
                "modelArn":        settings.BEDROCK_MODEL_ARN,
                "retrievalConfiguration": service._build_retrieval_config(5),
                "generationConfiguration": {
                    "inferenceConfig": {
                        "textInferenceConfig": {
                            "maxTokens":   2000,
                            "temperature": 0.1,
                        }
                    }
                    # NO promptTemplate
                }
            }
        }
    }

    import asyncio
    response = await asyncio.to_thread(
        service.bedrock_agent_runtime.retrieve_and_generate,
        **request_params
    )

    has_citations = "citations" in response
    citation_count = len(response.get("citations", []))

    assert has_citations, "Bedrock returned NO citations even without custom prompt — KB config issue"
    assert citation_count > 0, f"Citations key exists but is empty: {response['citations']}"
    
    print(f"\n✅ Default prompt citations: {citation_count} citations returned")
    print(f"Response keys: {list(response.keys())}")