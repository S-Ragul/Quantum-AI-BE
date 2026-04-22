from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(..., max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)

class ChatResponse(BaseModel):
    response: str
    conversation_stage: str
    is_safe: bool
