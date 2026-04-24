from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict]
    primary_source: Optional[Dict] = None
    session_id: Optional[str] = None
    metadata: Dict = {}