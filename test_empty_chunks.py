# test_empty_chunks.py
import boto3
from utils.config import settings

client = boto3.client("bedrock-agent-runtime", region_name=settings.AWS_REGION)

# Broad queries that should return lots of chunks
queries = ["lead", "product", "service", "request", "step"]

empty_count = 0
total_count = 0
empty_uris = {}

for q in queries:
    resp = client.retrieve(
        knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
        retrievalQuery={"text": q},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 20}}
    )
    for r in resp.get("retrievalResults", []):
        total_count += 1
        uri = r.get("location", {}).get("s3Location", {}).get("uri", "?")
        content = r.get("content", {}).get("text", "").strip()
        if not content:
            empty_count += 1
            empty_uris[uri] = empty_uris.get(uri, 0) + 1

print(f"\n{'='*60}")
print(f"Total chunks examined: {total_count}")
print(f"Empty chunks: {empty_count} ({100*empty_count/total_count:.1f}%)")
print(f"\nFiles producing empty chunks:")
for uri, count in sorted(empty_uris.items(), key=lambda x: -x[1]):
    print(f"  {count}x  {uri.split('/')[-1]}")
