import boto3
from utils.config import settings

def test_kb_connection():
    try:
        print(f"Testing Knowledge Base: {settings.KNOWLEDGE_BASE_ID}")
        print(f"Region: {settings.AWS_REGION}")
        print(f"Model ARN: {settings.BEDROCK_MODEL_ARN}")
        print("-" * 60)
        
        # Initialize client
        bedrock_agent_runtime = boto3.client(
            'bedrock-agent-runtime',
            region_name=settings.AWS_REGION
        )
        
        # Simple test query
        response = bedrock_agent_runtime.retrieve_and_generate(
            input={'text': 'What is the helpline number?'},
            retrieveAndGenerateConfiguration={
                'type': 'KNOWLEDGE_BASE',
                'knowledgeBaseConfiguration': {
                    'knowledgeBaseId': settings.KNOWLEDGE_BASE_ID,
                    'modelArn': settings.BEDROCK_MODEL_ARN
                }
            }
        )
        
        print("✅ SUCCESS! Knowledge Base is connected!")
        print("-" * 60)
        print("Answer:", response['output']['text'][:200] + "...")
        print("-" * 60)
        
        if 'sessionId' in response:
            print(f"Session ID: {response['sessionId']}")
        
        if 'citations' in response:
            print(f"Found {len(response.get('citations', []))} citations")
        
        return True
        
    except Exception as e:
        print("❌ ERROR! Connection failed!")
        print("-" * 60)
        print(f"Error: {str(e)}")
        print("-" * 60)
        return False

if __name__ == "__main__":
    test_kb_connection()
