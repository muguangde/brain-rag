"""
Orchestration: Intent -> Guard -> Retrieval -> Rerank -> Synthesis.
支持 CrewAI 编排（USE_CREWAI=1）或内置函数链（默认）。
"""
import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.config import INTENT_MODEL, VitalityConfig
from retrieval.cascade import ChunkResult, cascade_search

logger = logging.getLogger(__name__)

MIN_RERANK_SCORE_FOR_SYNTHESIS = 0.4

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
    route_info: Optional[dict] = field(default=None)


# ---------------------------------------------------------------------------
# Prompt 常量
# ---------------------------------------------------------------------------

ROUTER_SYSTEM_PROMPT = """你是一个查询路由器。根据用户问题，判断两件事并以 JSON 格式输出：

1. intent：问题意图
   - general：日常闲聊、通用百科、天气、翻译、数学计算等
   - business：涉及医药研发、临床试验、GCP法规、AI+药物研发、分子模拟、公司专利/技术/内部文档、RAG/量化金融等专业领域

2. strategy：查询增强策略（仅当 intent=business 时有效）
   - none：问题是完整的句子且表述清晰具体，可以直接用原文检索，无需改写
   - hyde：问题很短（≤6个词）、只有关键词、或非常抽象笼统，缺少足够语义信息，需要生成假设性文档来辅助向量检索。例如"药物警戒""膜蛋白模拟""RAG 医学""多智能体"这类短查询都应选 hyde
   - decompose：问题包含多个独立子问题或需要多步骤回答（含"和""以及""同时""分别"等）

只输出 JSON，不要添加其他内容。示例：
{"intent": "business", "strategy": "none"}
{"intent": "general", "strategy": "none"}
{"intent": "business", "strategy": "hyde"}
{"intent": "business", "strategy": "decompose"}"""

HYDE_SYSTEM = (
    "你是一个学术文档助手。请根据用户问题，生成一段简短的假设性回答（100字以内），"
    "风格模仿正式学术/企业文档，用于向量检索。只输出假设性回答，不要添加其他说明。"
)

# stepback 暂时禁用：当前模型对此类问题识别不稳定，待模型能力提升后恢复
# STEPBACK_SYSTEM = (
#     "你是一个查询改写助手。请将用户的具体问题改写为一个更宏观、更抽象的背景问题，"
#     "用于在知识库中检索更广泛的背景资料。只输出改写后的问题，不要添加说明。"
# )

DECOMPOSE_SYSTEM = (
    "你是一个查询分析助手。请将用户的复合问题拆分为 2-4 个独立的子问题，"
    "每行一个，用于分别检索。只输出问题列表，不要编号，不要添加说明。"
)

MERGE_SYSTEM = (
    "你是一个企业知识库助手。用户提出了一个复合问题，"
    "我已将其拆解为子问题并分别查找了答案。"
    "请综合所有子问题的回答，给出一个完整、连贯的最终回答。"
    "用纯文本回答，禁止使用任何 Markdown 格式。"
)


# ---------------------------------------------------------------------------
# 通用 LLM 辅助调用
# ---------------------------------------------------------------------------

def _call_llm_simple(
    system_prompt: str,
    user_prompt: str,
    model_override: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 512,
    trace_tag: str = "llm_simple",
) -> Optional[str]:
    """通用轻量 LLM 调用。成功返回文本，失败返回 None。"""
    from core.llm_config import get_openai_client, load_llm_config

    client = get_openai_client()
    config = load_llm_config()
    if not client or not config:
        logger.warning("%s: LLM not configured", trace_tag)
        return None

    model = model_override or config.model
    t0 = time.perf_counter()
    logger.info("%s_start model=%s prompt_len=%d", trace_tag, model, len(user_prompt))
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = (resp.choices[0].message.content or "").strip()
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(
            "%s_done model=%s answer_len=%d elapsed_ms=%.0f",
            trace_tag, model, len(text), elapsed,
        )
        return text
    except Exception as e:
        elapsed = (time.perf_counter() - t0) * 1000
        logger.warning(
            "%s_failed model=%s error=%s elapsed_ms=%.0f",
            trace_tag, model, e, elapsed,
        )
        return None


# ---------------------------------------------------------------------------
# Intent Agent：一次 LLM 调用输出 intent + strategy
# ---------------------------------------------------------------------------

def _classify_intent(query: str) -> dict:
    """
    一次 LLM 调用同时输出 intent + strategy。
    返回 {"intent": "general"|"business", "strategy": "none"|"hyde"|"decompose"}
    """
    default = {"intent": "business", "strategy": "none"}
    raw = _call_llm_simple(
        ROUTER_SYSTEM_PROMPT,
        f"用户问题：{query}",
        model_override=INTENT_MODEL,
        temperature=0.1,
        max_tokens=64,
        trace_tag="intent_router",
    )
    if not raw:
        logger.warning("intent_router_fallback query=%.80s reason=llm_returned_none", query)
        return default
    try:
        obj = json.loads(raw)
        intent = obj.get("intent", "business")
        strategy = obj.get("strategy", "none")
        if intent not in ("general", "business"):
            intent = "business"
        if strategy not in ("none", "hyde", "decompose"):
            strategy = "none"
        if intent == "general":
            strategy = "none"
        logger.info(
            "intent_router_result query=%.80s intent=%s strategy=%s",
            query, intent, strategy,
        )
        return {"intent": intent, "strategy": strategy}
    except (json.JSONDecodeError, AttributeError, TypeError) as e:
        logger.warning("intent_router_parse_failed raw=%.100s error=%s", raw, e)
        return default


# ---------------------------------------------------------------------------
# Query Enhancement 策略（各自独立，按 strategy 路由调用）
# ---------------------------------------------------------------------------

def _hyde_generate(query: str) -> str:
    """
    HyDE：让 LLM 生成假设性答案用于向量检索。
    失败时返回原 query。
    """
    result = _call_llm_simple(
        HYDE_SYSTEM,
        query,
        model_override=INTENT_MODEL,
        temperature=0.3,
        max_tokens=256,
        trace_tag="hyde_generate",
    )
    if result:
        logger.info("hyde_generate_result query=%.80s hyde_len=%d", query, len(result))
        return result
    logger.info("hyde_generate_fallback query=%.80s reason=llm_failed", query)
    return query


# stepback 暂时禁用：当前模型对此类问题识别不稳定，待模型能力提升后恢复
# def _step_back_generate(query: str) -> str:
#     """
#     Step-Back Prompting：生成更宏观的背景问题。
#     失败时返回原 query。
#     """
#     result = _call_llm_simple(
#         STEPBACK_SYSTEM,
#         query,
#         model_override=INTENT_MODEL,
#         temperature=0.3,
#         max_tokens=128,
#         trace_tag="stepback_generate",
#     )
#     if result:
#         logger.info("stepback_generate_result query=%.80s stepback_len=%d", query, len(result))
#         return result
#     logger.info("stepback_generate_fallback query=%.80s reason=llm_failed", query)
#     return query


def _decompose_subquestions(query: str) -> List[str]:
    """
    子问题拆解：将复合问题拆为 2-4 个独立子问题。
    失败时返回 [query]。
    """
    raw = _call_llm_simple(
        DECOMPOSE_SYSTEM,
        query,
        model_override=INTENT_MODEL,
        temperature=0.3,
        max_tokens=512,
        trace_tag="decompose",
    )
    if not raw:
        logger.info("decompose_fallback query=%.80s reason=llm_failed", query)
        return [query]

    sub_qs = [line.strip() for line in raw.splitlines() if line.strip()]
    sub_qs = sub_qs[:4]

    if not sub_qs:
        logger.info("decompose_fallback query=%.80s reason=empty_result", query)
        return [query]

    logger.info(
        "decompose_result query=%.80s sub_count=%d sub_queries=%s",
        query, len(sub_qs), [sq[:60] for sq in sub_qs],
    )
    return sub_qs


# ---------------------------------------------------------------------------
# Intent Enhance 路由（根据 strategy 只走单一分支）
# ---------------------------------------------------------------------------

def _intent_enhance(query: str, strategy: str) -> Tuple[List[str], bool]:
    """
    根据路由结果执行对应的单一增强策略。
    返回 (enhanced_queries, is_decompose)
    """
    q = query.strip()
    if not q:
        return [], False

    logger.info("enhance_strategy strategy=%s query=%.80s", strategy, q)

    if strategy == "decompose":
        sub_qs = _decompose_subquestions(q)
        if len(sub_qs) > 1:
            logger.info("enhance_result strategy=decompose original=%.80s sub_queries=%s", q, [s[:60] for s in sub_qs])
            return sub_qs, True
        logger.info("enhance_decompose_fallback query=%.80s reason=single_result", q)
        return [q], False

    if strategy == "hyde":
        hyde_doc = _hyde_generate(q)
        queries = [q]
        if hyde_doc and hyde_doc != q:
            queries.append(hyde_doc)
            logger.info("enhance_result strategy=hyde original=%.80s hyde_doc=%.120s", q, hyde_doc)
        else:
            logger.info("enhance_result strategy=hyde original=%.80s hyde_doc=NONE(fallback_to_original)", q)
        return queries, False

    # stepback 暂时禁用：当前模型对此类问题识别不稳定
    # if strategy == "stepback":
    #     sb_q = _step_back_generate(q)
    #     queries = [q]
    #     if sb_q and sb_q != q:
    #         queries.append(sb_q)
    #     return queries, False

    # strategy == "none"
    return [q], False


def _answer_general_direct(query: str) -> tuple:
    """通用问题直接调用 LLM，不走检索"""
    from core.llm_config import get_openai_client, load_llm_config
    client = get_openai_client()
    config = load_llm_config()
    if not client or not config:
        return "暂时无法回答，请配置 LLM。", 0.5
    prompt = "你是艾科智汇的企业知识库助手。用户的问题与知识库内容无关，请直接基于你的知识简洁回答。"
    t0 = time.perf_counter()
    logger.info("general_direct_start query=%.80s", query)
    try:
        resp = client.chat.completions.create(
            model=config.model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": query},
            ],
            temperature=0.3,
            max_tokens=config.max_tokens,
        )
        answer = (resp.choices[0].message.content or "").strip()
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(
            "general_direct_done query=%.80s answer_len=%d elapsed_ms=%.0f",
            query, len(answer), elapsed,
        )
        return answer, 0.75
    except Exception as e:
        elapsed = (time.perf_counter() - t0) * 1000
        logger.warning("general_direct_failed query=%.80s error=%s elapsed_ms=%.0f", query, e, elapsed)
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
# 单路 RAG 管道（可复用：主管道 / 子问题管道）
# ---------------------------------------------------------------------------

def _run_sub_query_pipeline(
    rerank_query: str,
    search_queries: List[str],
    collection,
    expr: Optional[str],
    top_k: int,
    search_cold: bool,
    use_rerank: bool,
    use_llm_synthesis: bool,
    trace_id: str,
    sub_tag: str = "main",
) -> Tuple[str, List[dict], float]:
    """
    单路 RAG 管道：多路检索 -> rerank -> parent 去重 -> 低分过滤 -> synthesis。
    返回 (answer, sources_list, confidence)。
    """
    t0 = time.perf_counter()
    logger.info(
        "pipeline_start trace_id=%s sub_tag=%s rerank_query=%.60s search_count=%d",
        trace_id, sub_tag, rerank_query, len(search_queries),
    )

    # --- Retrieval ---
    results: List[ChunkResult] = []
    for q in search_queries:
        r = cascade_search(
            q, collection,
            expr=expr, top_k=top_k * 2,
            search_cold=search_cold, trace_id=trace_id,
        )
        results.extend(r)
    # chunk_id 去重，保留最高分
    seen_ids: Dict[str, ChunkResult] = {}
    for r in results:
        if r.chunk_id not in seen_ids or r.score > seen_ids[r.chunk_id].score:
            seen_ids[r.chunk_id] = r
    results = sorted(seen_ids.values(), key=lambda x: x.score, reverse=True)[:top_k * 2]

    logger.info(
        "pipeline_search trace_id=%s sub_tag=%s hits=%d",
        trace_id, sub_tag, len(results),
    )

    if not results:
        logger.info("pipeline_no_results trace_id=%s sub_tag=%s", trace_id, sub_tag)
        return "未找到相关知识点。", [], 0.0

    # --- Rerank ---
    synthesis_top_k = 3
    rerank_candidate_k = synthesis_top_k * 3
    if use_rerank and results:
        try:
            from retrieval.reranker import rerank
            results = rerank(rerank_query, results, top_k=rerank_candidate_k)
            logger.info(
                "pipeline_rerank trace_id=%s sub_tag=%s top_k=%d top_ids=%s",
                trace_id, sub_tag, len(results),
                [(r.chunk.parent_id or r.chunk_id)[:8] for r in results],
            )
        except Exception as e:
            logger.warning("pipeline_rerank_failed trace_id=%s sub_tag=%s error=%s", trace_id, sub_tag, e)
            results = results[:rerank_candidate_k]
    else:
        results = results[:rerank_candidate_k]

    # --- Parent 去重 ---
    seen_parent: Dict[str, ChunkResult] = {}
    for r in results:
        pid = r.chunk.parent_id or r.chunk_id
        if pid not in seen_parent or r.score > seen_parent[pid].score:
            seen_parent[pid] = r
    dedup_results = sorted(seen_parent.values(), key=lambda x: x.score, reverse=True)[:synthesis_top_k]
    logger.info(
        "pipeline_dedup trace_id=%s sub_tag=%s before=%d after=%d chunks=%s",
        trace_id, sub_tag, len(results), len(dedup_results),
        [(r.chunk_id[:8], round(r.score, 4)) for r in dedup_results],
    )

    # --- 低分过滤 ---
    filtered = [r for r in dedup_results if r.score >= MIN_RERANK_SCORE_FOR_SYNTHESIS]
    if not filtered and dedup_results:
        filtered = [dedup_results[0]]
        logger.info(
            "pipeline_filter trace_id=%s sub_tag=%s threshold=%.2f kept=0 fallback_top1=%s",
            trace_id, sub_tag, MIN_RERANK_SCORE_FOR_SYNTHESIS, dedup_results[0].chunk_id[:8],
        )
    else:
        logger.info(
            "pipeline_filter trace_id=%s sub_tag=%s threshold=%.2f before=%d after=%d",
            trace_id, sub_tag, MIN_RERANK_SCORE_FOR_SYNTHESIS, len(dedup_results), len(filtered),
        )
    results = filtered

    # --- Synthesis ---
    if use_llm_synthesis:
        try:
            from agents.llm_synthesis import synthesize_with_llm
            answer, confidence = synthesize_with_llm(rerank_query, results, trace_id=trace_id)
        except Exception as e:
            logger.warning("pipeline_synthesis_failed trace_id=%s sub_tag=%s error=%s", trace_id, sub_tag, e)
            answer, confidence = _fallback_synthesis(results)
    else:
        answer, confidence = _fallback_synthesis(results)

    logger.info(
        "pipeline_synthesis trace_id=%s sub_tag=%s answer_len=%d confidence=%.2f",
        trace_id, sub_tag, len(answer), confidence,
    )

    sources = [
        {
            "chunk_id": r.chunk_id,
            "parent_id": r.chunk.parent_id,
            "partition": r.partition,
            "score": r.score,
            "dept_id": r.chunk.dept_id,
            "vitality_score": r.chunk.vitality_score,
            "doc_source": r.chunk.doc_source,
            "content": r.content,
            "parent_content": r.chunk.parent_content or r.content,
        }
        for r in results
    ]

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(
        "pipeline_done trace_id=%s sub_tag=%s sources=%d elapsed_ms=%.0f",
        trace_id, sub_tag, len(sources), elapsed,
    )
    return answer, sources, confidence


# ---------------------------------------------------------------------------
# 子问题合并综合
# ---------------------------------------------------------------------------

def _merge_sub_answers(
    original_query: str,
    sub_results: List[dict],
    trace_id: str,
) -> Tuple[str, List[dict], float]:
    """
    合并多个子问题回答，生成最终综合回答。
    sub_results: [{"question": str, "answer": str, "sources": list, "confidence": float}, ...]
    返回 (final_answer, merged_sources, avg_confidence)
    """
    logger.info(
        "merge_sub_answers_start trace_id=%s sub_count=%d",
        trace_id, len(sub_results),
    )

    parts = []
    for r in sub_results:
        parts.append(f"子问题：{r['question']}\n回答：{r['answer']}")
    user_prompt = f"原始问题：{original_query}\n\n" + "\n\n".join(parts) + "\n\n请综合以上信息回答原始问题。"

    result = _call_llm_simple(
        MERGE_SYSTEM,
        user_prompt,
        trace_tag="merge_sub_answers",
    )

    if result:
        final_answer = result
    else:
        logger.warning("merge_sub_answers_fallback trace_id=%s reason=llm_failed", trace_id)
        final_answer = "\n\n".join(r["answer"] for r in sub_results)

    # 合并所有子问题的 sources，按 chunk_id 去重，取 score 最高的 top-5
    MERGE_TOP_K = 5
    seen_chunk_ids: set = set()
    merged_sources: List[dict] = []
    for r in sub_results:
        for s in r["sources"]:
            cid = s.get("chunk_id", "")
            if cid not in seen_chunk_ids:
                seen_chunk_ids.add(cid)
                merged_sources.append(s)
    merged_sources.sort(key=lambda s: s.get("score", 0), reverse=True)
    merged_sources = merged_sources[:MERGE_TOP_K]

    avg_conf = sum(r["confidence"] for r in sub_results) / max(len(sub_results), 1)

    logger.info(
        "merge_sub_answers_done trace_id=%s final_len=%d merged_sources=%d avg_confidence=%.2f",
        trace_id, len(final_answer), len(merged_sources), avg_conf,
    )
    return final_answer, merged_sources, avg_conf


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
    skip_qa_cache: bool = False,
) -> QueryResponse:
    """
    全链路 RAG：Intent -> Guard -> Retrieval -> Rerank -> Synthesis。
    """
    trace_id = (
        generate_trace_id()
        if TRACE_AVAILABLE
        else f"tr_{uuid.uuid4().hex[:12]}_{int(time.time()*1000)}"
    )

    t_query_start = time.perf_counter()
    logger.info("=" * 72)
    logger.info(
        "rag_query_start trace_id=%s user_id=%s query=%s",
        trace_id, user_id, user_query[:80],
    )

    # 0. Redis QA 缓存命中检查（在意图识别之前，省掉 LLM 调用）
    if skip_qa_cache:
        logger.info("qa_cache skipped trace_id=%s (skip_qa_cache=True)", trace_id)
    else:
        try:
            from store.redis_store import match_qa_bm25
            cache_hit = match_qa_bm25(user_query, threshold=VitalityConfig().qa_cache_bm25_threshold)
            if cache_hit:
                qa_id, cached_answer, cached_sources, cached_confidence, bm25_score = cache_hit
                logger.info("qa_cache_hit trace_id=%s qa_id=%s bm25=%.2f", trace_id, qa_id, bm25_score)
                return QueryResponse(
                    answer=cached_answer,
                    trace_id=trace_id,
                    sources=cached_sources,
                    confidence=cached_confidence,
                    route_info={"intent": "cache_hit", "strategy": "none"},
                )
        except Exception as e:
            logger.warning("qa_cache check failed: %s, fallback to retrieval", e)

    # 1. Intent 分类 + 增强策略路由（一次 LLM 调用）
    route = _classify_intent(user_query)
    intent_type = route["intent"]
    strategy = route["strategy"]

    if TRACE_AVAILABLE:
        log_intent(
            trace_id, user_query,
            [user_query],
            intent_type=intent_type,
        )

    # 1.1 通用问题直接走 LLM
    if intent_type == "general":
        answer, confidence = _answer_general_direct(user_query)
        logger.info("intent=general direct_llm trace_id=%s", trace_id)
        return QueryResponse(
            answer=answer, trace_id=trace_id, sources=[],
            confidence=confidence, route_info=route,
        )

    # 2. 查询增强（只走命中的单一策略）
    enhanced_queries, is_decompose = _intent_enhance(user_query, strategy)

    if not enhanced_queries:
        return QueryResponse(
            answer="请输入有效问题。", trace_id=trace_id, sources=[],
            confidence=0.0, route_info=route,
        )

    # 3. Guard：构建权限过滤
    expr = _guard_build_expr(user_id)
    perm = USER_PERMISSIONS.get(user_id, USER_PERMISSIONS["default"])
    if TRACE_AVAILABLE:
        log_guard_pre(trace_id, user_id, perm["dept_id"], perm["access_tags"], expr or "(no filter)")

    # 4. 分支执行
    if is_decompose:
        # --- 子问题拆解模式：每个子问题并发走完整管道 ---
        import concurrent.futures

        logger.info(
            "decompose_mode trace_id=%s sub_count=%d queries=%s",
            trace_id, len(enhanced_queries), [sq[:50] for sq in enhanced_queries],
        )

        def _run_one_sub(args):
            idx, sq = args
            sub_tag = f"sub_{idx+1}"
            logger.info(
                "sub_pipeline_start trace_id=%s sub_tag=%s query=%.80s",
                trace_id, sub_tag, sq,
            )
            try:
                ans, srcs, conf = _run_sub_query_pipeline(
                    rerank_query=sq,
                    search_queries=[sq],
                    collection=collection,
                    expr=expr,
                    top_k=top_k,
                    search_cold=search_cold,
                    use_rerank=use_rerank,
                    use_llm_synthesis=use_llm_synthesis,
                    trace_id=trace_id,
                    sub_tag=sub_tag,
                )
                logger.info(
                    "sub_pipeline_done trace_id=%s sub_tag=%s answer_len=%d sources=%d",
                    trace_id, sub_tag, len(ans), len(srcs),
                )
                return {"question": sq, "answer": ans, "sources": srcs, "confidence": conf}
            except Exception as e:
                logger.warning(
                    "sub_pipeline_failed trace_id=%s sub_tag=%s error=%s",
                    trace_id, sub_tag, e,
                )
                return None

        # 子问题管道全为 IO 密集型（向量检索 + rerank + LLM），ThreadPoolExecutor 并发执行
        max_workers = min(len(enhanced_queries), 4)
        t_parallel_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = list(executor.map(_run_one_sub, enumerate(enhanced_queries)))
        t_parallel_elapsed = (time.perf_counter() - t_parallel_start) * 1000

        # 按原始子问题顺序过滤失败结果，保留 index 对应关系
        sub_results: List[dict] = [r for r in futures if r is not None]
        logger.info(
            "decompose_parallel_done trace_id=%s total=%d succeeded=%d elapsed_ms=%.0f",
            trace_id, len(enhanced_queries), len(sub_results), t_parallel_elapsed,
        )

        if not sub_results:
            return QueryResponse(
                answer="未找到相关知识点。", trace_id=trace_id,
                sources=[], confidence=0.0, route_info=route,
            )

        final_answer, merged_sources, confidence = _merge_sub_answers(
            user_query, sub_results, trace_id,
        )

        if not skip_qa_cache:
            _async_record_visits(collection, merged_sources)

        if TRACE_AVAILABLE:
            chunk_ids = [s["chunk_id"] for s in merged_sources]
            log_synthesis(trace_id, chunk_ids, None, final_answer[:200])

        total_ms = (time.perf_counter() - t_query_start) * 1000
        logger.info(
            "rag_query_done trace_id=%s mode=decompose answer_len=%d sources=%d total_ms=%.0f",
            trace_id, len(final_answer), len(merged_sources), total_ms,
        )
        return QueryResponse(
            answer=final_answer, trace_id=trace_id,
            sources=merged_sources, confidence=confidence,
            route_info=route,
        )

    else:
        # --- 正常模式（none / hyde）：合并检索 + 统一 rerank ---
        logger.info(
            "normal_mode trace_id=%s strategy=%s search_queries=%d",
            trace_id, strategy, len(enhanced_queries),
        )
        answer, sources, confidence = _run_sub_query_pipeline(
            rerank_query=user_query,
            search_queries=enhanced_queries,
            collection=collection,
            expr=expr,
            top_k=top_k,
            search_cold=search_cold,
            use_rerank=use_rerank,
            use_llm_synthesis=use_llm_synthesis,
            trace_id=trace_id,
            sub_tag="main",
        )

        if not skip_qa_cache:
            _async_record_visits(collection, sources)

        if TRACE_AVAILABLE:
            chunk_ids = [s["chunk_id"] for s in sources]
            log_retrieval(
                trace_id, chunk_ids,
                [s["score"] for s in sources],
                {},
                circuit_breaker_hit=False,
            )
            log_synthesis(trace_id, chunk_ids, None, answer[:200])

        total_ms = (time.perf_counter() - t_query_start) * 1000
        logger.info(
            "rag_query_done trace_id=%s mode=%s answer_len=%d sources=%d total_ms=%.0f",
            trace_id, strategy, len(answer), len(sources), total_ms,
        )
        return QueryResponse(
            answer=answer, trace_id=trace_id,
            sources=sources, confidence=confidence,
            route_info=route,
        )


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

_visit_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="visit_rec")


def _async_record_visits(collection, sources: List[dict]):
    """异步记录访问（parent + child），不阻塞主链路。"""
    try:
        from evolve.realtime_updater import record_visit
        ids_to_record: set = set()
        for s in sources:
            ids_to_record.add(s.get("chunk_id", ""))
            pid = s.get("parent_id")
            if pid and pid != s.get("chunk_id"):
                ids_to_record.add(pid)
        ids_to_record.discard("")

        def _do_record():
            for cid in ids_to_record:
                try:
                    record_visit(collection, cid)
                except Exception as _e:
                    logger.debug("record_visit async: %s", _e)

        _visit_executor.submit(_do_record)
    except Exception as e:
        logger.debug("record_visit setup: %s", e)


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
