from pydantic import BaseModel, HttpUrl


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    minio_path: str
    status: str


class DuplicateErrorResponse(BaseModel):
    error: str
    existing_filename: str
    uploaded_at: str


class UrlUploadRequest(BaseModel):
    url: HttpUrl
    max_depth: int | None = None
    force: bool = False


class UrlUploadResponse(BaseModel):
    url: str
    domain: str
    chunks_indexed: int
    pages_scraped: int
    status: str = "success"
    message: str = ""
