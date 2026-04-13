"""
SCM 主编排 — 符合 Pearl SCM 数学框架的完整因果推理流程。

五步推理流程：
  Step 1  cascade_search 检索证据 chunks
  Step 2  LLM 提取因果三元组
  Step 3  构建因果图 + SCM 结构方程
  Step 4  Pearl SCM 计算：
            4a. d-分离检验（确认活跃因果路径）
            4b. 后门准则 + 调整公式（消除混淆偏差）
            4c. 双网络反事实（针对反事实查询）
  Step 5  LLM 综合 SCM 计算结果生成自然语言结论
"""
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from causal.extractor import CausalTriple, extract_from_chunks
from causal.graph import CausalGraph

logger = logging.getLogger(__name__)

REASON_SYSTEM = """你是生物医药因果推理专家，基于结构因果模型（Pearl SCM）的严格计算结果回答问题。

输出结构（纯文本，禁止 Markdown）：
1. 因果结论：是否存在活跃因果路径（附 d-分离检验结论），因果方向与强度
2. 混淆控制：使用的后门调整集 Z，调整后因果效应估计值 P(Y=1|do(X=1))
3. 推理链：用"A —[关系]→ B —[关系]→ C"格式描述经验证的因果路径
4. 置信度：高/中/低，结合结构方程外生方差说明不确定性来源
5. 反事实分析（仅当问题含干预性假设时）：双网络法计算的 Y 事实值、反事实值及个体处理效应(ITE)

若信息不足，明确说明缺失的关键证据，不要编造。"""

_COUNTERFACTUAL_KEYWORDS = ("如果", "假设", "假如", "若", "干预", "阻断", "抑制后", "敲除")


@dataclass
class CausalResult:
    query: str
    answer: str

    # 图结构信息
    causal_chain: List[dict]              # BFS 路径步骤（经 d-分离验证）
    triples: List[dict]                   # 提取的原始三元组（含系数符号）

    # Pearl SCM 计算结果
    d_sep_result: bool                    # True=X⊥Y|∅（无活跃路径）False=存在因果路径
    adjustment_set: Optional[List[str]]   # 后门调整集 Z（None=不可识别）
    causal_effect: Optional[float]        # P(Y=1|do(X=1))，后门调整后无偏估计
    counterfactual: Optional[dict]        # 双网络法反事实结果

    # 综合置信度（基于结构方程外生方差）
    confidence: float

    # 元数据
    trace_id: str
    elapsed_ms: float
    sources: List[dict] = field(default_factory=list)


def _build_reason_prompt(
    query: str,
    triples: List[CausalTriple],
    paths: List[List[dict]],
    dsep: bool,
    adj_set: Optional[Set[str]],
    causal_effect: Optional[float],
    cf_result: Optional[dict],
) -> str:
    """构建包含完整 Pearl SCM 计算结果的 LLM 推理 prompt。"""

    triples_text = "\n".join(
        f"  • {t.cause} —[{t.relation}]→ {t.effect}"
        f"（α={'+' if t.confidence > 0 else ''}{t.confidence:.2f}，"
        f"置信度 {abs(t.confidence):.2f}）"
        for t in triples[:20]
    )

    dsep_text = (
        "d-分离检验（Bayes Ball）：X 与 Y 之间存在活跃因果路径，不独立。"
        if not dsep else
        "d-分离检验（Bayes Ball）：X 与 Y 在空条件集下 d-分离，可能无直接因果关联。"
    )

    paths_text = ""
    if paths:
        paths_text = "\n\nBFS 因果路径（经图结构验证）：\n" + "\n".join(
            "  " + " → ".join(
                f"{s['from']} —[{s['relation']}]→ {s['to']}"
                for s in p
            )
            for p in paths[:5]
        )

    adj_text = ""
    if adj_set is not None:
        z_str = "{" + ", ".join(sorted(adj_set)) + "}" if adj_set else "∅（无混淆变量）"
        adj_text = f"\n\n后门调整集 Z = {z_str}（满足后门准则，Pearl Definition 3.3.1）"
        if causal_effect is not None:
            adj_text += f"\n后门调整后因果效应：P(Y=1 | do(X=1)) = {causal_effect:.4f}"
    elif not dsep:
        adj_text = "\n\n警告：未找到满足后门准则的调整集，因果效应估计可能存在混淆偏差。"

    cf_text = ""
    if cf_result:
        cf_text = (
            f"\n\n反事实分析（双网络法，Pearl Chapter 7）：\n"
            f"  干预节点：{cf_result['intervention_node']}\n"
            f"  目标节点：{cf_result['target_node']}\n"
            f"  事实值：Y(X={cf_result['x_factual']}) = {cf_result['y_factual']:.4f}\n"
            f"  反事实值：Y(X={cf_result['x_counter']}) = {cf_result['y_counterfactual']:.4f}\n"
            f"  个体处理效应 ITE = {cf_result['ite']:.4f}"
        )

    return (
        f"用户问题：{query}\n\n"
        f"提取的因果三元组（含有符号系数）：\n{triples_text}\n\n"
        f"{dsep_text}"
        f"{paths_text}"
        f"{adj_text}"
        f"{cf_text}"
    )


def _compute_confidence(
    graph: CausalGraph,
    triples: List[CausalTriple],
    paths: List[List[dict]],
    causal_effect: Optional[float],
    dsep: bool,
) -> float:
    """
    基于 Pearl SCM 框架计算综合置信度。

    优先使用后门调整后的因果效应作为置信度基础：
      · 因果效应已识别（adj_set 存在）→ 用 causal_effect
      · 因果效应未识别 → 用三元组平均置信度 + 路径奖励
    再扣除结构方程外生方差的不确定性惩罚：
      · 外生方差越大（父节点解释力弱）→ 扣分越多
    d-分离成立则基础置信度打折。
    """
    # 基础置信度
    if causal_effect is not None:
        base = causal_effect
    elif triples:
        avg = sum(abs(t.confidence) for t in triples) / len(triples)
        path_bonus = min(len(paths) * 0.04, 0.15)
        base = avg + path_bonus
    else:
        base = 0.1

    # 外生方差惩罚（σ_i 越大，未解释的背景因素越多）
    if graph.scm and graph.scm.equations:
        avg_exo = sum(
            eq.exogenous_std for eq in graph.scm.equations.values()
        ) / len(graph.scm.equations)
        base -= avg_exo * 0.2  # 外生不确定性折扣

    # d-分离成立（可能无因果关联）打折
    if dsep:
        base *= 0.5

    return round(min(max(base, 0.0), 0.95), 3)


def run_causal_query(
    query: str,
    collection,
    user_id: str = "system",
    top_k: int = 6,
    search_cold: bool = False,
    model_override: Optional[str] = None,
) -> CausalResult:
    """
    完整的 Pearl SCM 因果推理入口。

    对外接口不变（与原 scm.py 相同），内部使用 Pearl SCM 数学框架：
    d-分离 + 后门准则 + 调整公式 + 双网络反事实。
    """
    t0 = time.perf_counter()
    trace_id = f"scm_{uuid.uuid4().hex[:10]}"
    logger.info("scm_start trace_id=%s query=%.80s", trace_id, query)

    # ── Step 1: 检索（复用 cascade_search + guard，零重复代码） ───────────────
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

    # ── Step 2: LLM 提取因果三元组 ────────────────────────────────────────────
    triples: List[CausalTriple] = extract_from_chunks(
        chunk_results, model_override=model_override,
    )

    if not triples:
        logger.info("scm_no_triples trace_id=%s", trace_id)
        return CausalResult(
            query=query,
            answer="知识库中未提取到足够的因果关系信息，建议补充相关文献后重试。",
            causal_chain=[], triples=[],
            d_sep_result=True, adjustment_set=None, causal_effect=None,
            counterfactual=None, confidence=0.0,
            trace_id=trace_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            sources=sources,
        )

    # ── Step 3: 构建因果图 + SCM 结构方程 ────────────────────────────────────
    graph = CausalGraph().build(triples)
    source_node, target_node = graph.match_entities(query)
    paths = graph.find_paths(source_node, target=target_node) if source_node else []
    logger.info(
        "scm_graph trace_id=%s nodes=%d triples=%d paths=%d source=%s target=%s",
        trace_id, len(graph.nodes), len(triples), len(paths), source_node, target_node,
    )

    # ── Step 4a: d-分离检验（Bayes Ball） ────────────────────────────────────
    dsep_result = True  # 默认：未知（无法识别节点时）
    if source_node and target_node:
        dsep_result = graph.d_separated(source_node, target_node, set())
        logger.info(
            "scm_dsep trace_id=%s X=%s Y=%s Z=empty dsep=%s",
            trace_id, source_node, target_node, dsep_result,
        )

    # ── Step 4b: 后门准则 + 调整公式 ─────────────────────────────────────────
    adjustment_set: Optional[Set[str]] = None
    causal_effect: Optional[float] = None

    if source_node and target_node and not dsep_result:
        # 存在活跃因果路径，尝试后门调整消除混淆
        adjustment_set = graph.find_adjustment_set(source_node, target_node)
        if adjustment_set is not None:
            causal_effect = graph.scm.backdoor_adjustment(
                source_node, target_node, adjustment_set,
            )
            logger.info(
                "scm_adjustment trace_id=%s Z=%s effect=%.4f",
                trace_id, adjustment_set, causal_effect,
            )
        else:
            logger.warning(
                "scm_no_adjustment_set trace_id=%s X=%s Y=%s "
                "— 因果效应不可识别（存在不可测混淆变量）",
                trace_id, source_node, target_node,
            )

    # ── Step 4c: 双网络反事实（反事实查询时触发） ────────────────────────────
    cf_result: Optional[dict] = None
    is_counterfactual = any(k in query for k in _COUNTERFACTUAL_KEYWORDS)

    if source_node and is_counterfactual:
        # 选择反事实目标节点：优先用 target_node，其次取第一个下游节点
        cf_target = target_node
        if cf_target is None:
            fwd = graph._fwd
            downstream = [child for (child, _, _, _) in fwd.get(source_node, [])]
            cf_target = downstream[0] if downstream else None

        if cf_target and graph.scm:
            y_fact, y_counter, ite = graph.scm.counterfactual_effect(
                X=source_node,
                Y=cf_target,
                x_factual=1.0,   # 事实：干预节点激活
                x_counter=0.0,   # 反事实：干预节点被抑制/切断
            )
            cf_result = {
                "intervention_node": source_node,
                "target_node": cf_target,
                "x_factual": 1.0,
                "x_counter": 0.0,
                "y_factual": y_fact,
                "y_counterfactual": y_counter,
                "ite": ite,
            }
            logger.info(
                "scm_counterfactual trace_id=%s X=%s Y=%s ITE=%.4f",
                trace_id, source_node, cf_target, ite,
            )

    # ── Step 5: LLM 综合 SCM 结果生成自然语言结论 ────────────────────────────
    from agents.orchestrate import _call_llm_simple

    user_prompt = _build_reason_prompt(
        query, triples, paths, dsep_result, adjustment_set, causal_effect, cf_result,
    )
    answer = _call_llm_simple(
        REASON_SYSTEM, user_prompt,
        model_override=model_override,
        temperature=0.2,
        max_tokens=1024,
        trace_tag="scm_reason",
    ) or "因果推理过程异常，请稍后重试。"

    # ── 置信度（基于 Pearl SCM 框架） ────────────────────────────────────────
    confidence = _compute_confidence(graph, triples, paths, causal_effect, dsep_result)

    causal_chain = [step for path in paths[:3] for step in path]
    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(
        "scm_done trace_id=%s dsep=%s adj_set=%s effect=%s "
        "confidence=%.3f chain_steps=%d elapsed_ms=%.0f",
        trace_id, dsep_result, adjustment_set, causal_effect,
        confidence, len(causal_chain), elapsed,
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
        d_sep_result=dsep_result,
        adjustment_set=sorted(adjustment_set) if adjustment_set is not None else None,
        causal_effect=causal_effect,
        counterfactual=cf_result,
        confidence=confidence,
        trace_id=trace_id,
        elapsed_ms=elapsed,
        sources=sources,
    )
