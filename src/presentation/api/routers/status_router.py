import asyncio

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["Upload"])

_JOB_TIMEOUT_SECS = 300  # 5 minutes max per job


@router.get("/upload/status/{job_id}")
async def upload_status(job_id: str, request: Request):
    """Poll the status of a background upload/ingest job."""
    job = request.app.state.job_store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.websocket("/ws/upload/{job_id}")
async def ws_upload_status(websocket: WebSocket, job_id: str):
    """Push job status updates over WebSocket — replaces client-side polling."""
    await websocket.accept()
    try:
        last_status = None
        elapsed = 0.0
        while elapsed < _JOB_TIMEOUT_SECS:
            job = websocket.app.state.job_store.get(job_id)
            if job is None:
                await websocket.send_json({"status": "error", "message": "Job not found"})
                break
            if job["status"] != last_status:
                await websocket.send_json(job)
                last_status = job["status"]
                if job["status"] in ("done", "duplicate", "failed"):
                    break
            await asyncio.sleep(0.4)
            elapsed += 0.4
        else:
            await websocket.send_json({"status": "error", "message": "Job timed out"})
    except WebSocketDisconnect:
        pass
