"""
SCM 独立 FastAPI Router。
挂载到 api/main.py 后提供 /api/causal/* 端点，完全独立，不修改任何现有路由。
"""
import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/causal", tags=["causal-scm"])


# ── Request / Response schema ─────────────────────────────────────────────────

class CausalQueryRequest(BaseModel):
    query: str = Field(..., description="因果查询问题，支持机制解释与反事实假设")
    user_id: str = Field(default="guest", description="用户 ID（用于权限过滤）")
    top_k: int = Field(default=6, ge=1, le=20, description="检索 chunk 数量")
    search_cold: bool = Field(default=False, description="是否搜索冷存储")
    model_override: Optional[str] = Field(default=None, description="指定 LLM 模型（不填则使用系统默认）")


class CausalChainStep(BaseModel):
    from_node: str = Field(alias="from")
    relation: str
    to: str
    confidence: float

    class Config:
        populate_by_name = True


class CausalQueryResponse(BaseModel):
    query: str
    answer: str
    causal_chain: List[dict]
    triples: List[dict]
    counterfactual: Optional[dict]
    confidence: float
    trace_id: str
    elapsed_ms: float
    sources: List[dict]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/query", response_model=CausalQueryResponse, summary="因果推理查询")
def causal_query(req: CausalQueryRequest):
    """
    因果推理专用接口。

    - 从知识库检索相关证据
    - 提取因果三元组，构建因果图
    - BFS 多跳路径推理
    - 反事实问题触发 do-calculus 干预分析
    - LLM 生成结构化因果结论
    """
    try:
        from api.state import get_collection
        collection = get_collection()
    except Exception as e:
        logger.error("causal_api_collection_failed error=%s", e)
        raise HTTPException(status_code=503, detail="知识库连接失败，请稍后重试。")

    from causal.scm import run_causal_query
    result = run_causal_query(
        query=req.query,
        collection=collection,
        user_id=req.user_id,
        top_k=req.top_k,
        search_cold=req.search_cold,
        model_override=req.model_override,
    )

    return CausalQueryResponse(
        query=result.query,
        answer=result.answer,
        causal_chain=result.causal_chain,
        triples=result.triples,
        counterfactual=result.counterfactual,
        confidence=result.confidence,
        trace_id=result.trace_id,
        elapsed_ms=result.elapsed_ms,
        sources=result.sources,
    )


@router.get("/health", summary="SCM 模块健康检查")
def causal_health():
    return {"status": "ok", "module": "causal-scm"}
