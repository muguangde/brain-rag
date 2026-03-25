"""
Orchestration: Intent -> Guard -> Retrieval -> Rerank -> Synthesis.
支持 CrewAI 编排（USE_CREWAI=1）或内置函数链（默认）。
"""
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional

from core.config import VitalityConfig
from retrieval.cascade import ChunkResult, cascade_search

logger = logging.getLogger(__name__)

try:
    from logging_ import (
        generate_trace_id,
        log_guard_pre,
        log_intent,
        log_retrieval,
        log_synthesis,
    )
    TRACE_AVAILABLE = True
except ImportError:
    TRACE_AVAILABLE = False


# 用户权限映射：dept_id="*" 表示不过滤，可查所有分区
USER_PERMISSIONS: Dict[str, dict] = {
    "default": {"dept_id": "*", "access_tags": ["public"]},
}
for _dept in ("research", "hr", "it", "legal", "ops", "admin", "product"):
    if _dept not in USER_PERMISSIONS:
        USER_PERMISSIONS[_dept] = {"dept_id": _dept, "access_tags": [_dept, "public"]}


@dataclass
class QueryResponse:
    answer: str
    trace_id: str
    sources: List[dict]
    confidence: float


# ---------------------------------------------------------------------------
# Intent Agent（基于 LLM Prompt）
# HyDE / Step-Back / 子问题拆解 三种增强策略
# ---------------------------------------------------------------------------

def _hyde_generate(query: str) -> str:
    """
    HyDE（Hypothetical Document Embeddings）：
    让 LLM 先凭借自身知识生成一段"假设性答案"，用该答案的向量代替问题向量做检索。
    目的：弥补短问题向量与长文档向量之间的语义距离。

    TODO: 调用 LLM，prompt 示例：
        "请根据以下问题写一段简短的假设性解答（100字以内），用于文档检索：\n{query}"
    返回假设性答案文本（str），失败时返回原 query。
    """
    return query


def _step_back_generate(query: str) -> str:
    """
    Step-Back Prompting：
    先让 LLM 生成一个更宏观、更抽象的"退一步问题"，再与原问题一起检索。
    目的：覆盖更宽泛的背景知识，提升召回率。

    TODO: 调用 LLM，prompt 示例：
        "请将下面这个具体问题改写为一个更宏观的背景问题（用于知识库检索）：\n{query}"
    返回退一步问题文本（str），失败时返回原 query。
    """
    return query


def _decompose_subquestions(query: str) -> List[str]:
    """
    子问题拆解（Query Decomposition）：
    让 LLM 将复杂、多意图的问题拆解为若干个独立的子问题，分别检索后合并结果。
    目的：解决多跳问题（Multi-hop QA）和联合问题（Conjunctive QA）。

    TODO: 调用 LLM，prompt 示例：
        "请将下面的复杂问题拆分为 2-4 个独立的子问题，每行一个，用于分别检索：\n{query}"
    返回子问题列表（List[str]），失败或单一问题时返回 [query]。
    """
    return [query]


def _intent_enhance(query: str) -> List[str]:
    """
    Intent Agent 主入口：综合应用 HyDE + Step-Back + 子问题拆解，
    生成多路增强查询，送入级联检索。
    当前为占位实现，三种策略均已桩好，逐步完善。
    """
    q = query.strip()
    if not q:
        return []

    enhanced: List[str] = []

    # 1. 原始问题保留
    enhanced.append(q)

    # 2. HyDE 假设性文档
    hyde_q = _hyde_generate(q)
    if hyde_q and hyde_q != q:
        enhanced.append(hyde_q)

    # 3. Step-Back 宏观问题
    stepback_q = _step_back_generate(q)
    if stepback_q and stepback_q != q:
        enhanced.append(stepback_q)

    # 4. 子问题拆解
    subqs = _decompose_subquestions(q)
    for sq in subqs:
        if sq and sq not in enhanced:
            enhanced.append(sq)

    return enhanced[:6]


def _classify_intent(query: str) -> str:
    """
    意图分类：判断是通用问题（直接 LLM 回答）还是知识库业务问题（走 RAG 链路）。
    当前统一走 RAG，后续接 LLM 分类。

    TODO: 调用 LLM，prompt 示例：
        "请判断用户问题属于哪类（只回答一个词）：
         - general：通用闲聊/百科/非企业内部知识
         - business：企业内部知识、学术研究、公司产品与业务
         用户问题：{query}"
    """
    return "business"


def _answer_general_direct(query: str) -> tuple:
    """通用问题直接调用 LLM，不走检索"""
    from core.llm_config import get_openai_client, load_llm_config
    client = get_openai_client()
    config = load_llm_config()
    if not client or not config:
        return "暂时无法回答，请配置 LLM。", 0.5
    prompt = "你是艾科智汇的企业知识库助手。用户的问题与知识库内容无关，请直接基于你的知识简洁回答。"
    try:
        resp = client.chat.completions.create(
            model=config.model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": query},
            ],
            temperature=0.5,
            max_tokens=config.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip(), 0.75
    except Exception as e:
        logger.warning("General LLM call failed: %s", e)
        return "抱歉，回答时出了点问题，请稍后再试。", 0.3


# ---------------------------------------------------------------------------
# Guard Agent
# ---------------------------------------------------------------------------

def _guard_build_expr(user_id: str) -> Optional[str]:
    """Guard Agent：根据 user_id 构建 Milvus 过滤表达式。dept_id=* 表示不过滤。"""
    perm = USER_PERMISSIONS.get(user_id, USER_PERMISSIONS["default"])
    dept = perm["dept_id"]
    if dept == "*" or not dept:
        return None
    return f'dept_id == "{dept}"'


# ---------------------------------------------------------------------------
# 主编排链路
# ---------------------------------------------------------------------------

def orchestrate_query(
    user_query: str,
    user_id: str,
    collection,
    top_k: int = 5,
    search_cold: bool = False,
    use_rerank: bool = True,
    use_llm_synthesis: bool = True,
) -> QueryResponse:
    """
    全链路 RAG：Intent -> Guard -> Retrieval -> Rerank -> Synthesis。
    """
    trace_id = (
        generate_trace_id()
        if TRACE_AVAILABLE
        else f"tr_{uuid.uuid4().hex[:12]}_{int(time.time()*1000)}"
    )

    logger.info(
        "rag_query_start trace_id=%s user_id=%s query=%s",
        trace_id, user_id, user_query[:80],
    )

    # 1. Intent 分类
    intent_type = _classify_intent(user_query)
    enhanced_queries = [] if intent_type == "general" else _intent_enhance(user_query)
    if TRACE_AVAILABLE:
        log_intent(
            trace_id, user_query,
            [user_query] if intent_type == "general" else enhanced_queries,
            intent_type=intent_type,
        )

    if intent_type == "general":
        answer, confidence = _answer_general_direct(user_query)
        logger.info("intent=general direct_llm trace_id=%s", trace_id)
        return QueryResponse(answer=answer, trace_id=trace_id, sources=[], confidence=confidence)

    if not enhanced_queries:
        return QueryResponse(answer="请输入有效问题。", trace_id=trace_id, sources=[], confidence=0.0)

    # 2. Guard：构建权限过滤
    expr = _guard_build_expr(user_id)
    perm = USER_PERMISSIONS.get(user_id, USER_PERMISSIONS["default"])
    if TRACE_AVAILABLE:
        log_guard_pre(trace_id, user_id, perm["dept_id"], perm["access_tags"], expr or "(no filter)")

    # 3. Retrieval：多路查询，合并去重
    t_query_start = time.perf_counter()
    results: List[ChunkResult] = []
    for q in enhanced_queries:
        r = cascade_search(
            q, collection,
            expr=expr, top_k=top_k * 2,
            search_cold=search_cold, trace_id=trace_id,
        )
        results.extend(r)
    results = sorted(results, key=lambda x: x.score, reverse=True)[: top_k * 2]

    partition_counts = {"hot": 0, "warm": 0, "cold": 0}
    for r in results:
        if r.partition in partition_counts:
            partition_counts[r.partition] += 1
    if TRACE_AVAILABLE:
        log_retrieval(
            trace_id,
            [r.chunk_id for r in results],
            [r.score for r in results],
            partition_counts,
            circuit_breaker_hit=len(results) > 0 and results[0].score > 0.9,
        )
    logger.info("retrieval_done trace_id=%s hits=%d", trace_id, len(results))

    # 4. Rerank：精排取 top3
    synthesis_top_k = 3
    if use_rerank and results:
        try:
            from retrieval.reranker import rerank
            results = rerank(user_query, results, top_k=synthesis_top_k)
            top_ids = [(r.chunk.parent_id or r.chunk_id)[:8] for r in results]
            logger.info(
                "rag_rerank_done trace_id=%s top_k=%d top_parent_ids=%s",
                trace_id, len(results), top_ids,
            )
        except Exception as e:
            logger.warning("rerank failed: %s, use original order", e)
            results = results[:synthesis_top_k]
    else:
        results = results[:synthesis_top_k]

    # 4.1 按 parent_id 去重：同 parent 只保留一条，优先保留父 chunk 自身（chunk_id==parent_id），
    # 父 chunk 不在结果中时才用分数最高的子 chunk（并继承父 chunk 的最高 rerank 分）
    logger.info(
        "rag_pre_dedup trace_id=%s chunks=%s",
        trace_id,
        [(r.chunk_id[:8], (r.chunk.parent_id or "")[:8], round(r.score, 4)) for r in results],
    )
    seen_parent: Dict[str, ChunkResult] = {}
    for r in results:
        pid = r.chunk.parent_id or r.chunk_id
        if pid not in seen_parent:
            seen_parent[pid] = r
        else:
            prev = seen_parent[pid]
            # 优先保留父 chunk 自身（chunk_id == parent_id）
            r_is_parent = (r.chunk_id == pid)
            prev_is_parent = (prev.chunk_id == pid)
            if r_is_parent and not prev_is_parent:
                # 切换为父 chunk，但继承子 chunk 的最高 rerank 分
                r.score = max(r.score, prev.score)
                seen_parent[pid] = r
            elif not r_is_parent and not prev_is_parent:
                # 两个都是子 chunk，保留分数高的
                if r.score > prev.score:
                    seen_parent[pid] = r
            # prev 是父 chunk 时保留 prev，但更新 score 为更高值
            elif prev_is_parent and not r_is_parent:
                prev.score = max(prev.score, r.score)

    dedup_results = sorted(seen_parent.values(), key=lambda x: x.score, reverse=True)[:synthesis_top_k]
    logger.info(
        "rag_post_dedup trace_id=%s chunks=%s",
        trace_id,
        [(r.chunk_id[:8], (r.chunk.parent_id or "")[:8], round(r.score, 4)) for r in dedup_results],
    )
    if len(dedup_results) < len(results):
        logger.info(
            "rag_dedup_by_parent trace_id=%s before=%d after=%d",
            trace_id, len(results), len(dedup_results),
        )
    results = dedup_results

    # 5. 记录访问（同 parent 只记一次，异步执行不阻塞主链路），todo这里先异步更新，milvus数据库写入可能会有性能问题，后期看把这些标量都统一迁到mysql或者redis里会更合适，需要评估
    try:
        import threading
        from evolve.realtime_updater import record_visit
        parent_ids = list({r.chunk.parent_id or r.chunk_id for r in results})
        def _async_record():
            for pid in parent_ids:
                try:
                    record_visit(collection, pid)
                except Exception as _e:
                    logger.debug("record_visit async: %s", _e)
        threading.Thread(target=_async_record, daemon=True).start()
    except Exception as e:
        logger.debug("record_visit: %s", e)

    # 6. Synthesis：LLM 生成回答
    if use_llm_synthesis:
        try:
            from agents.llm_synthesis import synthesize_with_llm
            answer, confidence = synthesize_with_llm(user_query, results, trace_id=trace_id)
        except Exception as e:
            logger.warning("LLM synthesis failed: %s, fallback", e)
            answer, confidence = _fallback_synthesis(results)
    else:
        answer, confidence = _fallback_synthesis(results)

    if TRACE_AVAILABLE:
        log_synthesis(trace_id, [r.chunk_id for r in results], None, answer[:200])

    sources = [
        {
            "chunk_id": r.chunk_id,
            "parent_id": r.chunk.parent_id,
            "partition": r.partition,
            "score": r.score,
            "dept_id": r.chunk.dept_id,
            "vitality_score": r.chunk.vitality_score,
            "doc_source": r.chunk.doc_source,
            "parent_content": r.chunk.parent_content or r.content,
        }
        for r in results
    ]

    total_ms = (time.perf_counter() - t_query_start) * 1000
    logger.info(
        "rag_query_done trace_id=%s answer_len=%d sources=%d total_ms=%.0f",
        trace_id, len(answer), len(sources), total_ms,
    )

    return QueryResponse(answer=answer, trace_id=trace_id, sources=sources, confidence=confidence)


def _fallback_synthesis(results: List[ChunkResult]) -> tuple:
    """无 LLM 时简单拼接"""
    if not results:
        return "未找到相关知识点。", 0.0
    parts = []
    for i, r in enumerate(results, 1):
        c = r.content[:500] + "..." if len(r.content) > 500 else r.content
        parts.append(f"[来源{i}]\n{c}")
    confidence = 0.75 if len(results) >= 2 else 0.6
    return "\n\n".join(parts), confidence


def orchestrate_query_entry(
    user_query: str,
    user_id: str,
    collection,
    top_k: int = 5,
    search_cold: bool = False,
) -> QueryResponse:
    """
    统一入口：USE_CREWAI=1 时走 CrewAI 编排，否则走内置链路。
    TODO: CrewAI 架构稳定后统一切换至 CrewAI。
    """
    if os.environ.get("USE_CREWAI", "0") == "1":
        try:
            from agents.crew_orchestrate import run_crew_query
            return run_crew_query(user_query, user_id, collection, top_k=top_k, search_cold=search_cold)
        except Exception as e:
            logger.warning("CrewAI fallback to built-in: %s", e)
    return orchestrate_query(
        user_query, user_id, collection,
        top_k=top_k, search_cold=search_cold,
        use_rerank=True, use_llm_synthesis=True,
    )
