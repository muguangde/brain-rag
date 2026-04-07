"""Feedback API: per-chunk like/dislike + answer-level like/dislike."""
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

from api.state import get_collection as _get_collection


class FeedbackRequest(BaseModel):
    chunk_id: str
    positive: bool


class AnswerChunk(BaseModel):
    chunk_id: str
    parent_id: str = ""
    score: float = 0.0


class AnswerFeedbackRequest(BaseModel):
    """
    v1: 前端回传 chunks（chunk_id, parent_id, score），内部使用无安全风险
    v1.1 必做项：迁移至 Redis 后端存储，前端改为只传 trace_id
    deadline: 反馈功能上线后 4 周内，或外部用户接入前（取先到者）
    """
    positive: bool
    chunks: List[AnswerChunk]


@router.post("/feedback")
def post_feedback(req: FeedbackRequest):
    from evolve.realtime_updater import record_feedback
    col = _get_collection()
    try:
        record_feedback(col, req.chunk_id, req.positive)
        return {"ok": True}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/feedback/answer")
def post_answer_feedback(req: AnswerFeedbackRequest):
    """整体回答点赞/踩：根据 rerank score 加权分配反馈到各 chunk。"""
    from evolve.realtime_updater import record_answer_feedback
    col = _get_collection()
    chunks = [
        {"chunk_id": c.chunk_id, "parent_id": c.parent_id, "score": c.score}
        for c in req.chunks
    ]
    try:
        result = record_answer_feedback(col, chunks, req.positive)
        return {"ok": True, **result}
    except (KeyError, AssertionError) as e:
        raise HTTPException(status_code=400, detail=str(e))
