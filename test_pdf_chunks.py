# test_pdf_chunks.py
import boto3
import json
from utils.config import settings

client = boto3.client("bedrock-agent-runtime", region_name=settings.AWS_REGION)

# Query with terms from DIFFERENT PARTS of the PDF
queries = [
    "Add Product click Add button Product Section",           # Step 5 content
    "Business Stream practice area sub-products pricing",      # Step 6 content
    "Add Attachments Submit lead submitted Request Item",      # Step 7-8 content
    "Sector Healthcare Government POC Type Primary",           # Step 4 content
]

for q in queries:
    print(f"\n{'='*60}\nQuery: {q}\n{'='*60}")
    resp = client.retrieve(
        knowledgeBaseId=settings.KNOWLEDGE_BASE_ID,
        retrievalQuery={"text": q},
        retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 10}}
    )
    for i, r in enumerate(resp.get("retrievalResults", []), 1):
        uri = r.get("location", {}).get("s3Location", {}).get("uri", "?")
        score = r.get("score", 0)
        content = r.get("content", {}).get("text", "")
        # Only show results from the Tender PDF
        if "Tender" in uri:
            print(f"\n--- Result {i} | score={score:.3f} | len={len(content)} ---")
            print(f"URI: {uri}")
            print(f"Content preview: {content[:300]}")
