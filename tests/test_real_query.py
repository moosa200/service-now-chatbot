# tests/test_real_query.py

import pytest
from app.services.bedrock_service import BedrockService


class TestRealQuery:
    
    @pytest.mark.asyncio
    async def test_real_gsm_packages_query(self):
        """Test actual Bedrock query for GSM packages"""
        
        service = BedrockService()
        
        result = await service.generate_response("how to lock multiproducts")
        
        print("\n" + "="*80)
        print("REAL QUERY RESULTS")
        print("="*80)
        print(f"Answer length: {len(result['answer'])}")
        print(f"Number of sources: {len(result['sources'])}")
        print("\nSources:")
        for idx, source in enumerate(result['sources'], 1):
            print(f"\n{idx}. {source.get('title', 'Unknown')}")
            print(f"   Score: {source.get('score', 'N/A')}")
            print(f"   Is Primary: {source.get('is_primary', False)}")
            print(f"   Rank: {source.get('rank', 'N/A')}")
        
        print("\nAnswer preview (first 200 chars):")
        print(result['answer'][:200])
        print("="*80)
        
        # Basic assertions
        assert "answer" in result
        assert "sources" in result
        assert len(result["sources"]) > 0