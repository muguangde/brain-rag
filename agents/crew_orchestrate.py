"""
CrewAI Agent 编排：Intent -> Guard -> Retrieval -> Synthesis。

设计原则：
  - 确定性环节（intent / guard / retrieval / post_guard）直接调用函数，
    不经过 CrewAI Agent reasoning，避免多余 LLM 调用。
  - CrewAI Crew 仅在需要 Agent 自主决策的环节启用（见 _CREW_EXTENSION_POINTS）。
  - 当前版本所有环节均为直接调用，CrewAI 框架作为扩展预留。

当 USE_CREWAI=1 时启用；否则回退到 orchestrate.orchestrate_query。
"""
import json
import logging
import os
import time
import concurrent.futures

from core.config import VitalityConfig

logger = logging.getLogger(__name__)

from crewai.tools import tool
from logging_ import (
    generate_trace_id,
    log_guard_pre,
    log_intent,
    log_retrieval,
    log_synthesis,
)


# =========================================================================
# CrewAI Tool 封装层 —— 复用 orchestrate.py 现有函数
# =========================================================================

def _make_tools(
    collection,
    user_id: str,
    user_query: str,
    top_k: int,
    search_cold: bool,
    trace_id: str,
):
    """
    动态构建 CrewAI Tool，通过闭包捕获 collection / user_id / trace_id 等上下文。
    返回 (classify_intent_tool, build_guard_tool, search_and_rerank_tool, synthesize_tool)。
    """
    from agents.orchestrate import (
        _classify_intent,
        _intent_enhance,
        _run_sub_query_pipeline,
        _merge_sub_answers,
    )
    from agents.guard import guard_build_expr, get_perm, apply_access_guard

    # 用闭包变量在 Tool 间传递结构化中间状态
    _shared: dict = {}

    # ---- 核心逻辑函数（供直接调用和 CrewAI Tool 共用）----

    def _do_classify(query: str) -> str:
        t0 = time.perf_counter()
        route = _classify_intent(query)
        intent_type = route["intent"]
        strategy = route["strategy"]

        log_intent(trace_id, query, [query], intent_type=intent_type)

        if intent_type == "general":
            _shared["route"] = route
            result = {"intent": intent_type, "strategy": strategy,
                      "enhanced_queries": [], "is_decompose": False}
        else:
            enhanced_queries, is_decompose = _intent_enhance(query, strategy)
            _shared["route"] = route
            logger.info(
                "crew_intent trace_id=%s intent=%s strategy=%s enhanced=%d elapsed_ms=%.0f",
                trace_id, intent_type, strategy, len(enhanced_queries),
                (time.perf_counter() - t0) * 1000,
            )
            result = {"intent": intent_type, "strategy": strategy,
                      "enhanced_queries": enhanced_queries,
                      "is_decompose": is_decompose}
        return json.dumps(result, ensure_ascii=False)

    def _do_guard(user_id_param: str) -> str:
        expr = guard_build_expr(user_id_param)
        perm = get_perm(user_id_param)
        _shared["expr"] = expr
        _shared["perm"] = perm

        log_guard_pre(
            trace_id, user_id_param,
            perm["dept_id"], perm["access_tags"],
            expr or "(no filter)",
        )

        logger.info(
            "crew_guard trace_id=%s user_id=%s dept=%s expr=%s",
            trace_id, user_id_param, perm["dept_id"], expr or "(no filter)",
        )
        return json.dumps({"expr": expr, "dept_id": perm["dept_id"],
                           "access_tags": perm["access_tags"]}, ensure_ascii=False)

    def _do_search(queries_json: str) -> str:
        t0 = time.perf_counter()
        try:
            queries = json.loads(queries_json)
        except json.JSONDecodeError:
            queries = [queries_json]

        expr = _shared.get("expr")
        route = _shared.get("route", {})
        is_decompose = route.get("strategy") == "decompose"

        if is_decompose and len(queries) > 1:
            def _run_one(args):
                idx, sq = args
                sub_tag = f"sub_{idx + 1}"
                ans, srcs, conf = _run_sub_query_pipeline(
                    rerank_query=sq, search_queries=[sq],
                    collection=collection, expr=expr,
                    top_k=top_k, search_cold=search_cold,
                    use_rerank=True, use_llm_synthesis=True,
                    trace_id=trace_id, sub_tag=sub_tag,
                )
                return {"question": sq, "answer": ans,
                        "sources": srcs, "confidence": conf}

            max_workers = min(len(queries), 4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = list(executor.map(_run_one, enumerate(queries)))
            sub_results = [r for r in futures if r is not None]

            if not sub_results:
                result = {"answer": "未找到相关知识点。", "sources": [], "confidence": 0.0,
                          "is_decompose": True}
            else:
                final_answer, merged_sources, confidence = _merge_sub_answers(
                    user_query, sub_results, trace_id,
                )
                result = {"answer": final_answer, "sources": merged_sources,
                          "confidence": confidence, "is_decompose": True}
        else:
            answer, sources, confidence = _run_sub_query_pipeline(
                rerank_query=user_query, search_queries=queries,
                collection=collection, expr=expr,
                top_k=top_k, search_cold=search_cold,
                use_rerank=True, use_llm_synthesis=True,
                trace_id=trace_id, sub_tag="main",
            )
            result = {"answer": answer, "sources": sources,
                      "confidence": confidence, "is_decompose": False}

        _shared["retrieval_result"] = result

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(
            "crew_retrieval trace_id=%s sources=%d confidence=%.2f is_decompose=%s elapsed_ms=%.0f",
            trace_id, len(result["sources"]), result["confidence"],
            result.get("is_decompose"), elapsed,
        )

        chunk_ids = [s.get("chunk_id", "") for s in result["sources"]]
        scores = [s.get("score", 0) for s in result["sources"]]
        log_retrieval(trace_id, chunk_ids, scores, {}, circuit_breaker_hit=False)

        return json.dumps(result, ensure_ascii=False)

    def _do_post_guard(retrieval_json: str) -> str:
        t0 = time.perf_counter()
        try:
            data = json.loads(retrieval_json)
        except json.JSONDecodeError:
            data = _shared.get("retrieval_result", {})

        answer = data.get("answer", "")
        sources = data.get("sources", [])
        confidence = data.get("confidence", 0.0)

        answer, sources, confidence = apply_access_guard(
            answer, sources, confidence, user_id,
        )

        chunk_ids = [s.get("chunk_id", "") for s in sources]
        log_synthesis(trace_id, chunk_ids, None, answer[:200])

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(
            "crew_post_guard trace_id=%s sources=%d confidence=%.2f elapsed_ms=%.0f",
            trace_id, len(sources), confidence, elapsed,
        )

        result = {"answer": answer, "sources": sources, "confidence": confidence}
        _shared["final_result"] = result
        return json.dumps(result, ensure_ascii=False)

    # ---- CrewAI Tool 包装（Agent 使用）----
    @tool("classify_and_enhance")
    def classify_and_enhance(query: str) -> str:
        """对用户问题做意图分类和 Query 增强。输入：用户原始问题。返回：JSON。"""
        return _do_classify(query)

    @tool("build_guard_expr")
    def build_guard_tool(user_id_param: str) -> str:
        """构建 Milvus 权限过滤表达式。输入：用户 ID。返回：JSON。"""
        return _do_guard(user_id_param)

    @tool("search_and_rerank")
    def search_and_rerank(queries_json: str) -> str:
        """在知识库中检索并精排。输入：JSON 数组(查询列表)。返回：JSON chunks。"""
        return _do_search(queries_json)

    @tool("apply_post_guard")
    def apply_post_guard(retrieval_json: str) -> str:
        """对检索结果做 access_tags 过滤和 NER 脱敏。输入：检索结果 JSON。返回：后处理后的 JSON。"""
        return _do_post_guard(retrieval_json)

    # 返回 CrewAI Tool 对象（供 Agent）+ 原始函数（供直接调用）+ 共享状态
    return (classify_and_enhance, build_guard_tool,
            search_and_rerank, apply_post_guard,
            _do_classify, _do_guard, _do_search, _do_post_guard,
            _shared)


# =========================================================================
# 主入口
# =========================================================================

def run_crew_query(
    user_query: str,
    user_id: str,
    collection,
    top_k: int = 5,
    search_cold: bool = False,
    trace_id: str = None,
):
    """
    CrewAI 全链路 RAG：Redis 缓存 -> Intent -> Guard -> Retrieval+Rerank -> Synthesis+NER。
    CrewAI 不可用时自动回退到内置编排链路。
    返回类型与 orchestrate.QueryResponse 一致。
    """
    from agents.orchestrate import (
        QueryResponse,
        _answer_general_direct,
        _async_record_visits,
        orchestrate_query,
    )

    trace_id = trace_id or generate_trace_id()

    t_start = time.perf_counter()
    logger.info("=" * 72)
    logger.info(
        "crew_query_start trace_id=%s user_id=%s query=%s",
        trace_id, user_id, user_query[:80],
    )

    # ------------------------------------------------------------------
    # 0. Redis QA 缓存前置（在 CrewAI 流程之前，省掉所有 Agent reasoning）
    # ------------------------------------------------------------------
    try:
        from store.redis_store import match_qa_bm25

        cache_hit = match_qa_bm25(
            user_query,
            threshold=VitalityConfig().qa_cache_bm25_threshold,
        )
        if cache_hit:
            qa_id, cached_answer, cached_sources, cached_confidence, bm25_score = cache_hit
            logger.info(
                "crew_qa_cache_hit trace_id=%s qa_id=%s bm25=%.2f",
                trace_id, qa_id, bm25_score,
            )
            return QueryResponse(
                answer=cached_answer,
                trace_id=trace_id,
                sources=cached_sources,
                confidence=cached_confidence,
                route_info={"intent": "cache_hit", "strategy": "none"},
            )
    except Exception as e:
        logger.warning("crew_qa_cache_check failed: %s", e)

    # ------------------------------------------------------------------
    # 1. 构建 Tool 函数（直接调用，不经过 Agent reasoning）
    # ------------------------------------------------------------------
    (classify_tool, guard_tool, retrieval_tool, post_guard_tool,
     _fn_classify, _fn_guard, _fn_search, _fn_post_guard,
     shared) = _make_tools(
        collection, user_id, user_query,
        top_k, search_cold, trace_id,
    )

    # ------------------------------------------------------------------
    # 2. 执行 RAG 管道（全部直接调函数，0 额外 LLM 调用）
    #
    # CrewAI 扩展点标记（当前不启用，未来按需开启）：
    #   [EXT-1] 多轮对话 / 追问澄清 → IntentAgent 自主决定是否追问
    #   [EXT-2] 多知识库路由 → RetrievalAgent 自主选择检索目标
    #   [EXT-3] 幻觉自检 → SynthesisAgent 自主决定是否重新检索
    #   详见文件末尾 _CREW_EXTENSION_POINTS
    # ------------------------------------------------------------------
    try:
        # --- Intent 分类 + Query 增强 ---
        intent_json = _fn_classify(user_query)
        try:
            intent_data = json.loads(intent_json)
        except json.JSONDecodeError:
            intent_data = shared.get("route", {})
            intent_data.setdefault("enhanced_queries", [])
            intent_data.setdefault("is_decompose", False)

        intent_type = intent_data.get("intent", "business")
        route = shared.get("route", {
            "intent": intent_type,
            "strategy": intent_data.get("strategy", "none"),
        })

        # --- General 意图：直接 LLM 回答 ---
        if intent_type == "general":
            answer, confidence = _answer_general_direct(user_query)
            total_ms = (time.perf_counter() - t_start) * 1000
            logger.info(
                "crew_query_done trace_id=%s mode=general answer_len=%d total_ms=%.0f",
                trace_id, len(answer), total_ms,
            )
            return QueryResponse(
                answer=answer, trace_id=trace_id, sources=[],
                confidence=confidence, route_info=route,
            )

        # --- Business 意图：Guard -> Retrieval+Rerank+Synthesis -> PostGuard ---
        enhanced_queries = intent_data.get("enhanced_queries", [user_query])
        if not enhanced_queries:
            return QueryResponse(
                answer="请输入有效问题。", trace_id=trace_id,
                sources=[], confidence=0.0, route_info=route,
            )

        _fn_guard(user_id)
        _fn_search(json.dumps(enhanced_queries, ensure_ascii=False))
        _fn_post_guard(
            json.dumps(shared.get("retrieval_result", {}), ensure_ascii=False)
        )

        final = shared.get("final_result", {})
        answer = final.get("answer", "处理失败，请重试。")
        sources = final.get("sources", [])
        confidence = final.get("confidence", 0.0)

        _async_record_visits(collection, sources)

        total_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "crew_query_done trace_id=%s mode=%s answer_len=%d sources=%d confidence=%.2f total_ms=%.0f",
            trace_id, route.get("strategy", "none"), len(answer),
            len(sources), confidence, total_ms,
        )
        return QueryResponse(
            answer=answer, trace_id=trace_id,
            sources=sources, confidence=confidence,
            route_info=route,
        )

    except Exception as e:
        logger.warning("CrewAI run failed: %s, fallback to built-in", e, exc_info=True)
        return orchestrate_query(
            user_query, user_id, collection,
            top_k=top_k, search_cold=search_cold,
        )


# =========================================================================
# CrewAI 扩展点说明（当前不启用，标记未来可能需要 Agent 自主决策的场景）
# =========================================================================
_CREW_EXTENSION_POINTS = """
当前 RAG 链路是确定性串行流水线，每一步输入输出明确，不需要 Agent 自主决策。
以下场景如果未来要支持，CrewAI 的 Agent reasoning 才有价值：

[EXT-1] 多轮对话 / 追问澄清
  - 场景：用户问题模糊（如"那个文件"），Agent 需自主决定是追问还是猜测
  - 实现：IntentAgent 增加 ask_clarification 工具，Agent 自主判断是否调用
  - 价值：Agent reasoning 决定"要不要追问" 这件事本身需要 LLM 推理

[EXT-2] 多知识库 / 多数据源路由
  - 场景：企业有多个独立知识库（内部文档库、学术论文库、工单系统），
          Agent 需根据问题类型自主选择检索哪个库，或同时检索多个库
  - 实现：RetrievalAgent 配备多个 search_tool（分别对应不同知识库），
          Agent 自主决定调哪几个、如何合并结果
  - 价值：路由逻辑无法用简单规则覆盖时，LLM reasoning 有不可替代性

[EXT-3] 幻觉自检 / 答案质量守卫
  - 场景：合成答案后，Agent 自主判断答案是否存在幻觉或与检索内容矛盾，
          如果不满意则重新调整检索策略重试
  - 实现：SynthesisAgent 增加 verify_answer 工具，Agent 自主决定是否重检索
  - 价值：retry 决策逻辑复杂（要不要换策略、换哪个），适合 LLM reasoning

[EXT-4] 工具动态组合（Hierarchical 模式）
  - 场景：Manager Agent 统筹多个专家 Agent，根据问题复杂度动态决定
          跳过某些环节（如简单问题跳过 rerank）或增加环节（如追加 web 搜索）
  - 实现：改用 Process.hierarchical，Manager Agent 动态调度
  - 价值：管道不再固定，Agent 自主编排流程
"""
