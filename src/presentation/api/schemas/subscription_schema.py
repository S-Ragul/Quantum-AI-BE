from pydantic import BaseModel


class SubscriptionResponse(BaseModel):
    id: str
    email: str
    created_at: str
