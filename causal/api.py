"""
SCM 独立 FastAPI Router（Pearl SCM 版本）。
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
    model_override: Optional[str] = Field(default=None, description="指定 LLM 模型")


class CausalQueryResponse(BaseModel):
    query: str
    answer: str

    # 图结构
    causal_chain: List[dict]
    triples: List[dict]

    # Pearl SCM 计算结果
    d_sep_result: bool = Field(description="True=X⊥Y|∅（d-分离）False=存在活跃因果路径")
    adjustment_set: Optional[List[str]] = Field(description="后门调整集 Z（满足后门准则）")
    causal_effect: Optional[float] = Field(description="P(Y=1|do(X=1))，后门调整后无偏估计")
    counterfactual: Optional[dict] = Field(description="双网络法反事实结果")

    confidence: float
    trace_id: str
    elapsed_ms: float
    sources: List[dict]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/query", response_model=CausalQueryResponse, summary="Pearl SCM 因果推理")
def causal_query(req: CausalQueryRequest):
    """
    因果推理专用接口（Pearl SCM 严格实现）。

    完整流程：
    1. 检索相关证据 chunks
    2. LLM 提取有符号因果三元组（含结构方程系数）
    3. 构建因果图 + SCM 结构方程（含外生变量 U_i）
    4. Bayes Ball d-分离检验
    5. 后门准则检验 + 调整公式计算 P(Y|do(X))
    6. 双网络法反事实（反事实查询时触发）
    7. LLM 生成结构化因果结论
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
        d_sep_result=result.d_sep_result,
        adjustment_set=result.adjustment_set,
        causal_effect=result.causal_effect,
        counterfactual=result.counterfactual,
        confidence=result.confidence,
        trace_id=result.trace_id,
        elapsed_ms=result.elapsed_ms,
        sources=result.sources,
    )


@router.get("/health", summary="SCM 模块健康检查")
def causal_health():
    return {"status": "ok", "module": "causal-scm-pearl"}
