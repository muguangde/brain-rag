"""
CrewAI Agent 编排：Intent -> Guard -> Retrieval -> Synthesis。
使用 CrewAI 的 Agent、Task、Crew 实现全链路 RAG。
当 USE_CREWAI=1 时启用；否则回退到 orchestrate.orchestrate_query。
"""
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

try:
    from crewai import Agent, Crew, Process, Task
    from crewai.tools import tool
    CREWAI_AVAILABLE = True
except ImportError:
    CREWAI_AVAILABLE = False


@dataclass
class QueryResponse:
    answer: str
    trace_id: str
    sources: List[dict]
    confidence: float


def run_crew_query(
    user_query: str,
    user_id: str,
    collection,
    top_k: int = 5,
    search_cold: bool = False,
    trace_id: str = None,
) -> QueryResponse:
    """
    执行 CrewAI RAG 流程：Intent -> Retrieval Agent -> Synthesis Agent。
    CrewAI 不可用时自动回退到内置编排链路。
    """
    from agents.orchestrate import (
        _classify_intent,
        _intent_enhance,
        _answer_general_direct,
        _guard_build_expr,
        orchestrate_query,
    )

    trace_id = trace_id or f"tr_{uuid.uuid4().hex[:16]}_{int(time.time() * 1000)}"
    logger.info(
        "CrewAI query start trace_id=%s user_id=%s query=%s",
        trace_id, user_id, user_query[:80],
    )

    if not CREWAI_AVAILABLE:
        logger.warning("CrewAI 未安装，回退到内置编排")
        return orchestrate_query(user_query, user_id, collection, top_k=top_k, search_cold=search_cold)

    # 1. Intent
    intent_type = _classify_intent(user_query)
    if intent_type == "general":
        answer, confidence = _answer_general_direct(user_query)
        return QueryResponse(answer=answer, trace_id=trace_id, sources=[], confidence=confidence)

    enhanced_queries = _intent_enhance(user_query)
    if not enhanced_queries:
        return QueryResponse(answer="请输入有效问题。", trace_id=trace_id, sources=[], confidence=0.0)

    # 2. Guard
    expr = _guard_build_expr(user_id)

    from retrieval.cascade import cascade_search
    from evolve.realtime_updater import record_visit

    synthesis_top_k = 3

    def _search_impl(query: str) -> str:
        raw = cascade_search(
            query, collection,
            expr=expr, top_k=top_k * 2,
            search_cold=search_cold, trace_id=trace_id,
        )
        seen_parent = {}
        for r in raw:
            pid = r.chunk.parent_id or r.chunk_id
            if pid not in seen_parent or r.score > seen_parent[pid].score:
                seen_parent[pid] = r
        results = sorted(seen_parent.values(), key=lambda x: x.score, reverse=True)[:synthesis_top_k]
        for r in results:
            try:
                record_visit(collection, r.chunk_id)
            except Exception:
                pass
        return json.dumps(
            [
                {
                    "chunk_id": r.chunk_id,
                    "parent_id": r.chunk.parent_id,
                    "content": r.content[:800],
                    "score": r.score,
                    "partition": r.partition,
                    "dept_id": r.chunk.dept_id,
                    "vitality_score": r.chunk.vitality_score,
                    "doc_source": r.chunk.doc_source,
                }
                for r in results
            ],
            ensure_ascii=False,
        )

    @tool("brain_memory_search")
    def brain_memory_search(query: str) -> str:
        """在企业知识库中搜索相关文档片段。输入：问题或子问题。返回：JSON 列表。"""
        return _search_impl(query)

    retrieval_agent = Agent(
        role="企业知识检索专家",
        goal="根据问题从企业知识库中检索最相关的文档片段",
        backstory=(
            "你是艾科智汇企业知识库的检索专家，负责从公司内部知识和学术论文中"
            "检索与用户问题最相关的文档片段。"
        ),
        tools=[brain_memory_search],
        verbose=True,
        allow_delegation=False,
    )

    synthesis_agent = Agent(
        role="企业知识问答专家",
        goal="基于检索到的文档生成准确、简洁的中文回答",
        backstory=(
            "你是艾科智汇的知识问答专家，擅长根据企业内部文档和学术论文提炼答案，"
            "直接回答问题，不在答案中标注来源编号。"
        ),
        verbose=True,
        allow_delegation=False,
    )

    retrieval_task = Task(
        description=(
            "对以下问题列表逐一调用 brain_memory_search 工具检索，合并结果按 score 排序取 top {top_k}。\n"
            "问题列表：{queries_json}\n"
            "只调用工具并输出合并后的 JSON 结果。"
        ),
        expected_output="JSON array of chunks with chunk_id, content, score, partition, dept_id, doc_source",
        agent=retrieval_agent,
        output_json=True,
    )

    synthesis_task = Task(
        description=(
            "根据检索结果，结合用户问题生成最终回答。\n"
            "用户问题：{user_query}\n"
            "要求：必须用中文回答，简洁准确，不编造，不在答案中标注来源编号等溯源说明。"
        ),
        expected_output="简洁准确的中文回答",
        agent=synthesis_agent,
        context=[retrieval_task],
    )

    crew = Crew(
        agents=[retrieval_agent, synthesis_agent],
        tasks=[retrieval_task, synthesis_task],
        process=Process.sequential,
        verbose=True,
    )

    inputs = {
        "user_query": user_query,
        "queries_json": json.dumps(enhanced_queries, ensure_ascii=False),
        "top_k": top_k,
    }

    try:
        result = crew.kickoff(inputs=inputs)
        output = str(result.raw) if hasattr(result, "raw") else str(result)

        sources = []
        for t in crew.tasks_output or []:
            try:
                s = str(t)
                if '"chunk_id"' in s:
                    import re
                    for m in re.finditer(
                        r'"chunk_id"\s*:\s*"([^"]+)"[^}]*"score"\s*:\s*([\d.]+)'
                        r'[^}]*"partition"\s*:\s*"([^"]+)"[^}]*"dept_id"\s*:\s*"([^"]+)"',
                        s,
                    ):
                        block = s[max(0, m.start() - 50): m.end() + 200]
                        pm = re.search(r'"parent_id"\s*:\s*"([^"]*)"', block)
                        ds = re.search(r'"doc_source"\s*:\s*"([^"]*)"', block)
                        sources.append({
                            "chunk_id": m.group(1),
                            "parent_id": pm.group(1) if pm else "",
                            "score": float(m.group(2)),
                            "partition": m.group(3),
                            "dept_id": m.group(4),
                            "vitality_score": 0.5,
                            "doc_source": ds.group(1) if ds else "",
                        })
            except Exception:
                pass

        return QueryResponse(
            answer=output.strip(),
            trace_id=trace_id,
            sources=sources or [{"chunk_id": "-", "parent_id": "-", "partition": "-", "score": 0, "dept_id": "-", "vitality_score": 0, "doc_source": ""}],
            confidence=0.85,
        )
    except Exception as e:
        logger.warning("CrewAI run failed: %s, fallback to built-in", e)
        return orchestrate_query(user_query, user_id, collection, top_k=top_k, search_cold=search_cold)
