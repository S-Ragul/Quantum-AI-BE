from pydantic import BaseModel


class MeetingResponse(BaseModel):
    id: str
    name: str
    email: str
    preferred_time: str
    created_at: str
