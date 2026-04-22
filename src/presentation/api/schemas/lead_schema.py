from pydantic import BaseModel


class LeadResponse(BaseModel):
    id: str
    name: str
    email: str
    phone: str
    created_at: str
