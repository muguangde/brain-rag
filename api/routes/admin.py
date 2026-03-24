"""Admin API: chunks list, promote, vitality."""
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter()

from api.state import get_collection as _get_collection


def _parent_chunks_only(chunks):
    """仅保留父 chunk（chunk_id == parent_id）"""
    return [c for c in chunks if c.chunk_id == c.parent_id]


@router.get("/chunks")
def list_chunks(
    dept_id: Optional[str] = None,
    partition: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    col = _get_collection()
    chunks = _parent_chunks_only(col.all_chunks())
    if dept_id:
        chunks = [c for c in chunks if c.dept_id == dept_id]
    if partition:
        chunks = [c for c in chunks if c.partition.value == partition]
    page = chunks[offset : offset + limit]
    return {
        "items": [
            {
                "chunk_id": c.chunk_id,
                "content_preview": c.content[:200] + "..." if len(c.content) > 200 else c.content,
                "visit_count": c.visit_count,
                "like_count": c.like_count,
                "vitality_score": c.vitality_score,
                "partition": c.partition.value,
                "dept_id": c.dept_id,
                "access_tags": c.access_tags,
                "doc_source": c.doc_source,
            }
            for c in page
        ],
        "total": len(chunks),
    }


class PromoteRequest(BaseModel):
    chunk_id: str


class MoveRequest(BaseModel):
    chunk_id: str
    target_partition: str  # hot | warm | cold


@router.post("/promote")
def promote_chunk(req: PromoteRequest):
    from evolve.realtime_updater import admin_force_promote
    col = _get_collection()
    try:
        admin_force_promote(col, req.chunk_id)
        return {"ok": True}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/move")
def move_chunk(req: MoveRequest):
    """移入 hot/warm/cold 区"""
    from evolve.realtime_updater import admin_force_move
    if req.target_partition not in ("hot", "warm", "cold"):
        raise HTTPException(status_code=400, detail="target_partition must be hot/warm/cold")
    col = _get_collection()
    try:
        admin_force_move(col, req.chunk_id, req.target_partition)
        return {"ok": True}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


class VitalityRequest(BaseModel):
    chunk_id: str
    vitality: float


@router.post("/vitality")
def set_vitality(req: VitalityRequest):
    from evolve.realtime_updater import admin_set_vitality
    col = _get_collection()
    try:
        admin_set_vitality(col, req.chunk_id, req.vitality)
        return {"ok": True}
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/stats")
def partition_stats():
    """分区统计：仅按父 chunk 计数"""
    col = _get_collection()
    parents = _parent_chunks_only(col.all_chunks())
    counts = {"hot": 0, "warm": 0, "cold": 0}
    for c in parents:
        p = c.partition.value
        if p in counts:
            counts[p] += 1
    return counts
