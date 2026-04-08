"""Query API."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()

from api.state import get_collection as _get_collection


class QueryRequest(BaseModel):
    query: str
    user_id: str = "default"
    top_k: int = 5
    search_cold: bool = False


@router.get("/users")
def get_users():
    """返回可用的 mock 用户列表，供前端人员切换下拉框使用。"""
    from agents.guard import USER_PERMISSIONS
    return [
        {
            "user_id": uid,
            "name": perm.get("name", uid),
            "dept_name": perm.get("dept_name", perm["dept_id"]),
            "dept_id": perm["dept_id"],
        }
        for uid, perm in USER_PERMISSIONS.items()
        if perm.get("name")
    ] + [{"user_id": "default", "name": "默认用户", "dept_name": "全部权限", "dept_id": "*"}]


class QueryResponse(BaseModel):
    answer: str
    trace_id: str
    sources: list
    confidence: float
    route_info: dict | None = None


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
        route_info=resp.route_info,
    )
