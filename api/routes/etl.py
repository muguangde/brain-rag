"""ETL ingest API."""
from typing import List

from fastapi import APIRouter, File, Form, UploadFile

router = APIRouter()

from api.state import get_collection as _get_collection


@router.post("/ingest")
async def ingest_file(
    file: UploadFile = File(...),
    dept_id: str = Form("default"),
    tags: str = Form("public"),
):
    """Upload and ingest document."""
    import tempfile
    import os
    from etl.pipeline import run_etl_pipeline

    suffix = os.path.splitext(file.filename or "doc")[1] or ".txt"
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] or ["public"]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
        content = await file.read()
        tf.write(content)
        tmp_path = tf.name

    try:
        col = _get_collection()
        n = run_etl_pipeline(tmp_path, tag_list, dept_id, col)
        return {"ok": True, "chunks_ingested": n}
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
