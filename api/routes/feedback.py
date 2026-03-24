"""Feedback API: like/dislike."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

from api.state import get_collection as _get_collection


class FeedbackRequest(BaseModel):
    chunk_id: str
    positive: bool


@router.post("/feedback")
def post_feedback(req: FeedbackRequest):
    from evolve.realtime_updater import record_feedback
    col = _get_collection()
    try:
        record_feedback(col, req.chunk_id, req.positive)
        return {"ok": True}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
