"""Query API."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

from api.state import get_collection as _get_collection


class QueryRequest(BaseModel):
    query: str
    user_id: str = "default"
    top_k: int = 5
    search_cold: bool = False


class QueryResponse(BaseModel):
    answer: str
    trace_id: str
    sources: list
    confidence: float


@router.post("/query", response_model=QueryResponse)
def post_query(req: QueryRequest):
    from agents.orchestrate import orchestrate_query_entry
    col = _get_collection()
    resp = orchestrate_query_entry(req.query, req.user_id, col, top_k=req.top_k, search_cold=req.search_cold)
    return QueryResponse(
        answer=resp.answer,
        trace_id=resp.trace_id,
        sources=resp.sources,
        confidence=resp.confidence,
    )
