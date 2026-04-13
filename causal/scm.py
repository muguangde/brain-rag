"""
SCM（Structural Causal Model）主编排。
对外暴露 run_causal_query()，独立于原有 orchestrate 链路，零侵入。
"""
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from causal.extractor import CausalTriple, extract_from_chunks
from causal.graph import CausalGraph

logger = logging.getLogger(__name__)

REASON_SYSTEM = """你是生物医药因果推理专家，基于提供的因果三元组和推理路径回答问题。

输出结构（纯文本，禁止 Markdown）：
1. 因果结论：是否存在因果关系，方向与强度
2. 推理链：用"A —[关系]→ B —[关系]→ C"格式描述
3. 置信度：高/中/低，并说明原因
4. 干预分析（仅当问题含"如果""假设""干预""阻断""敲除"时）：切断某节点后下游变化

若信息不足，明确说明缺失的关键证据，不要编造。"""

_COUNTERFACTUAL_KEYWORDS = ("如果", "假设", "假如", "若", "干预", "阻断", "抑制后", "敲除")


@dataclass
class CausalResult:
    query: str
    answer: str
    causal_chain: List[dict]         # [{from, relation, to, confidence}, ...]
    triples: List[dict]              # 提取的原始三元组
    counterfactual: Optional[Dict]   # 干预分析结果（intervention_node → 下游影响）
    confidence: float
    trace_id: str
    elapsed_ms: float
    sources: List[dict] = field(default_factory=list)


def run_causal_query(
    query: str,
    collection,
    user_id: str = "system",
    top_k: int = 6,
    search_cold: bool = False,
    model_override: Optional[str] = None,
) -> CausalResult:
    """
    独立 SCM 推理入口。完整流程：
      1. cascade_search 检索相关 chunks（复用现有模块）
      2. LLM 提取因果三元组
      3. 构建因果图，BFS 多跳路径查找
      4. do-calculus 干预分析（反事实问题时触发）
      5. LLM 生成因果推理结论
    """
    t0 = time.perf_counter()
    trace_id = f"scm_{uuid.uuid4().hex[:10]}"
    logger.info("scm_start trace_id=%s query=%.80s", trace_id, query)

    # ── Step 1: 检索（复用 cascade_search + guard）────────────────────────────
    from retrieval.cascade import cascade_search
    from agents.guard import guard_build_expr

    expr = guard_build_expr(user_id)
    chunk_results = cascade_search(
        query, collection,
        expr=expr,
        top_k=top_k * 2,
        search_cold=search_cold,
        trace_id=trace_id,
    )
    logger.info("scm_retrieval trace_id=%s hits=%d", trace_id, len(chunk_results))

    sources = [
        {
            "chunk_id": cr.chunk_id,
            "doc_source": cr.chunk.doc_source,
            "score": cr.score,
            "partition": cr.partition,
        }
        for cr in chunk_results[:top_k]
    ]

    # ── Step 2: 因果三元组提取 ────────────────────────────────────────────────
    triples: List[CausalTriple] = extract_from_chunks(
        chunk_results, model_override=model_override,
    )

    if not triples:
        logger.info("scm_no_triples trace_id=%s", trace_id)
        return CausalResult(
            query=query,
            answer="知识库中未提取到足够的因果关系信息，建议补充相关文献后重试。",
            causal_chain=[], triples=[], counterfactual=None,
            confidence=0.0, trace_id=trace_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            sources=sources,
        )

    # ── Step 3: 构建因果图 + 多跳路径 ────────────────────────────────────────
    graph = CausalGraph().build(triples)
    source_node, target_node = graph.match_entities(query)
    paths = graph.find_paths(source_node, target=target_node) if source_node else []
    logger.info(
        "scm_graph trace_id=%s nodes=%d triples=%d paths=%d source=%s target=%s",
        trace_id, len(graph.nodes), len(triples), len(paths), source_node, target_node,
    )

    # ── Step 4: 干预分析（反事实问题）────────────────────────────────────────
    cf_result: Optional[Dict] = None
    if source_node and any(k in query for k in _COUNTERFACTUAL_KEYWORDS):
        cf_result = graph.counterfactual(source_node)
        logger.info(
            "scm_counterfactual trace_id=%s intervention=%s downstream=%d",
            trace_id, source_node, len(cf_result),
        )

    # ── Step 5: LLM 因果推理 ──────────────────────────────────────────────────
    from agents.orchestrate import _call_llm_simple

    triples_text = "\n".join(
        f"  • {t.cause} —[{t.relation}]→ {t.effect}（置信度 {t.confidence:.2f}）"
        for t in triples[:20]
    )

    paths_text = ""
    if paths:
        paths_text = "\n\n多跳推理路径：\n" + "\n".join(
            "  " + " → ".join(
                f"{s['from']} —[{s['relation']}]→ {s['to']}" for s in p
            )
            for p in paths[:5]
        )

    cf_text = ""
    if cf_result:
        downstream = "、".join(list(cf_result.keys())[:10])
        cf_text = (
            f"\n\n干预节点：{source_node}\n"
            f"下游受影响实体：{downstream}"
        )

    user_prompt = (
        f"用户问题：{query}\n\n"
        f"提取的因果三元组：\n{triples_text}"
        f"{paths_text}{cf_text}"
    )

    answer = _call_llm_simple(
        REASON_SYSTEM, user_prompt,
        model_override=model_override,
        temperature=0.2,
        max_tokens=1024,
        trace_tag="scm_reason",
    ) or "因果推理过程异常，请稍后重试。"

    # ── 置信度计算 ────────────────────────────────────────────────────────────
    avg_conf = sum(t.confidence for t in triples) / len(triples)
    path_bonus = min(len(paths) * 0.04, 0.15)
    confidence = round(min(avg_conf + path_bonus, 0.95), 3)

    causal_chain = [step for path in paths[:3] for step in path]
    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(
        "scm_done trace_id=%s confidence=%.3f chain_steps=%d elapsed_ms=%.0f",
        trace_id, confidence, len(causal_chain), elapsed,
    )

    return CausalResult(
        query=query,
        answer=answer,
        causal_chain=causal_chain,
        triples=[
            {
                "cause": t.cause,
                "relation": t.relation,
                "effect": t.effect,
                "confidence": t.confidence,
                "source_chunk_id": t.source_chunk_id,
            }
            for t in triples
        ],
        counterfactual=cf_result,
        confidence=confidence,
        trace_id=trace_id,
        elapsed_ms=elapsed,
        sources=sources,
    )
