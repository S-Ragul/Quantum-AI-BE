import time
import uuid

from fastapi import APIRouter, Request, UploadFile, File, Query, HTTPException, BackgroundTasks

from src.presentation.api.schemas.upload_schema import UrlUploadRequest
from src.presentation.api.rate_limiter import limiter
from src.application.exceptions import DuplicateDocumentError
from src.domain.utils.url_safety import validate_url_safe
from src.infrastructure.observability.app_logger import logger

router = APIRouter(tags=["Upload"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_JOB_TTL_SECONDS = 3600  # 1 hour — completed jobs older than this are purged


def _purge_stale_jobs(job_store: dict) -> None:
    """Remove job entries older than _JOB_TTL_SECONDS. Called lazily on each new upload."""
    cutoff = time.time() - _JOB_TTL_SECONDS
    stale = [k for k, v in job_store.items() if v.get("created_at", 0) < cutoff]
    for k in stale:
        del job_store[k]
    if stale:
        logger.debug(f"job_store | purged {len(stale)} stale jobs")


# ── Background workers ────────────────────────────────────────────────────────

def _run_brochure_upload(
    job_id: str,
    file_bytes: bytes,
    filename: str,
    force: bool,
    upload_use_case,
    job_store: dict,
    catalog_svc=None,
    app_state=None,
) -> None:
    try:
        result = upload_use_case.execute(file_bytes, filename, force)
        if catalog_svc is not None and app_state is not None:
            app_state.kb_catalog = catalog_svc.build()
            logger.info("KB catalog refreshed after brochure upload")
        job_store[job_id] = {
            "status": "done",
            "message": "Uploaded",
        }
        logger.info(f"Background upload done | job={job_id} | chunks={result['chunks_indexed']}")
    except DuplicateDocumentError as e:
        job_store[job_id] = {
            "status": "duplicate",
            "message": f"This file has already been indexed as **{e.existing_filename}**.",
        }
    except Exception as e:
        logger.error(f"Background upload failed | job={job_id} | error: {e}", exc_info=True)
        job_store[job_id] = {"status": "failed", "message": f"Upload failed: {e}"}


def _run_url_ingest(
    job_id: str,
    url: str,
    max_depth,
    force: bool,
    ingest_url_use_case,
    job_store: dict,
    catalog_svc=None,
    app_state=None,
) -> None:
    try:
        result = ingest_url_use_case.execute(url=url, max_depth=max_depth, force=force)
        if catalog_svc is not None and app_state is not None:
            app_state.kb_catalog = catalog_svc.build()
            logger.info(f"KB catalog refreshed after URL ingest | domain={result['domain']}")
        job_store[job_id] = {
            "status": "done",
            "message": (
                f"I've gone through the content from **{result['domain']}**. "
                "What would you like to know?"
            ),
        }
        logger.info(f"Background URL ingest done | job={job_id} | domain={result['domain']}")
    except DuplicateDocumentError as e:
        job_store[job_id] = {
            "status": "duplicate",
            "message": "This URL content has already been indexed. What would you like to know?",
        }
    except Exception as e:
        logger.error(f"Background URL ingest failed | job={job_id} | error: {e}", exc_info=True)
        job_store[job_id] = {"status": "failed", "message": f"Ingestion failed: {e}"}


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/upload/brochure", status_code=202)
@limiter.limit("20/minute")
async def upload_brochure(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    force: bool = Query(default=False),
):
    logger.info(f"POST /upload/brochure | file={file.filename} | force={force}")

    file_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large. Maximum allowed size is 50 MB.")
    if not file_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=422, detail="File must be a valid PDF (invalid magic bytes).")

    job_id = str(uuid.uuid4())
    _purge_stale_jobs(request.app.state.job_store)
    request.app.state.job_store[job_id] = {
        "status": "processing",
        "message": f"Processing **{file.filename}**...",
        "created_at": time.time(),
    }
    background_tasks.add_task(
        _run_brochure_upload,
        job_id, file_bytes, file.filename, force,
        request.app.state.upload_use_case,
        request.app.state.job_store,
        request.app.state.kb_catalog_svc,
        request.app.state,
    )
    return {"job_id": job_id, "status": "processing"}


@router.post("/upload/url", status_code=202)
@limiter.limit("5/minute")
async def upload_url(
    request: Request,
    background_tasks: BackgroundTasks,
    body: UrlUploadRequest,
):
    url_str = str(body.url)
    logger.info(f"POST /upload/url | url={url_str}")

    try:
        validate_url_safe(url_str)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    job_id = str(uuid.uuid4())
    _purge_stale_jobs(request.app.state.job_store)
    request.app.state.job_store[job_id] = {
        "status": "processing",
        "message": "Scraping and indexing content...",
        "created_at": time.time(),
    }
    background_tasks.add_task(
        _run_url_ingest,
        job_id, url_str, body.max_depth, body.force,
        request.app.state.ingest_url_use_case,
        request.app.state.job_store,
        request.app.state.kb_catalog_svc,
        request.app.state,
    )
    return {"job_id": job_id, "status": "processing"}
