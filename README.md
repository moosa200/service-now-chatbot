# ServiceNow Knowledge Base API

AI-powered API for answering questions using AWS Bedrock Knowledge Base and Claude AI.

## Features

- 🤖 Natural language question answering
- 📚 Source attribution from knowledge base
- 💬 Context-aware follow-up questions
- ⚡ Fast response times (2-4 seconds)

## Tech Stack

- **Backend:** FastAPI (Python)
- **AI:** AWS Bedrock + Claude 3.5 Sonnet
- **Storage:** S3 (knowledge base documents)
- **Deployment:** EC2

## Quick Start

### Prerequisites

```bash
pip install fastapi uvicorn boto3 pydantic-settings python-dotenv
```

### Configuration

Create `.env` file:

```env
AWS_REGION=us-east-1
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
KNOWLEDGE_BASE_ID=your_kb_id
BEDROCK_MODEL_ARN=arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0
```

### Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## API Usage

### Endpoint

```
POST /api/v1/chat
```

### Request

```json
{
  "question": "How do I submit a ticket?",
  "session_id": null
}
```

### Response

```json
{
  "answer": "To submit a ticket...",
  "sources": [
    {
      "uri": "s3://bucket/article.txt",
      "score": 0.95
    }
  ],
  "session_id": "abc-123"
}
```

### cURL Example

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I reset my password?","session_id":null}'
```

### JavaScript Example

```javascript
const response = await fetch('http://localhost:8000/api/v1/chat', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    question: "How do I submit a ticket?",
    session_id: null
  })
});

const data = await response.json();
console.log(data.answer);
console.log(data.sources);
```

## API Documentation

Interactive docs: `http://localhost:8000/docs`

## Project Structure

```
service-now-chatbot/
├── app/
│   ├── models/
│   │   └── chat.py          # Request/response models
│   ├── routers/
│   │   └── chat.py          # API endpoints
│   ├── services/
│   │   ├── bedrock_service.py  # AWS Bedrock integration
│   │   └── s3_service.py       # S3 operations
│   └── static/
│       └── chat.html        # Demo UI
├── utils/
│   └── config.py            # Configuration
├── main.py                  # FastAPI app
└── .env                     # Environment variables
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `AWS_REGION` | Yes | AWS region |
| `AWS_ACCESS_KEY_ID` | Yes | AWS credentials |
| `AWS_SECRET_ACCESS_KEY` | Yes | AWS credentials |
| `KNOWLEDGE_BASE_ID` | Yes | Bedrock KB ID |
| `BEDROCK_MODEL_ARN` | Yes | Claude model ARN |
| `S3_BUCKET_NAME` | No | For document management |
| `DATA_SOURCE_ID` | No | For KB sync |

## Health Check

```bash
curl http://localhost:8000/health
```

## License

MIT
