"""
Cascade search: Hot -> Warm -> Cold，使用稠密+稀疏 RRF 混合检索。
权重：dense 0.7 / sparse 0.3。
"""
import logging
import time
from dataclasses import dataclass
from typing import List, Optional

from core.config import VitalityConfig
from core.models import Chunk, Partition

logger = logging.getLogger(__name__)

try:
    from etl.embedder import encode, sparse_to_milvus_format
except ImportError:
    encode = None
    sparse_to_milvus_format = None

DENSE_WEIGHT = 0.7
SPARSE_WEIGHT = 0.3


@dataclass
class ChunkResult:
    chunk_id: str
    score: float
    partition: str
    content: str
    chunk: Chunk


def cascade_search(
    query: str,
    collection,
    expr: Optional[str] = None,
    top_k: int = 10,
    config: Optional[VitalityConfig] = None,
    search_cold: bool = False,
    trace_id: Optional[str] = None,
    dense_weight: float = DENSE_WEIGHT,
    sparse_weight: float = SPARSE_WEIGHT,
) -> List[ChunkResult]:
    """
    Stage 1: Hot only, circuit break if top1 > 0.9
    Stage 2: Hot + Warm, circuit break if top1 > 0.7
    Stage 3: Cold (if search_cold or no results)
    """
    if config is None:
        config = VitalityConfig()

    tid = trace_id or ""
    use_milvus = hasattr(collection, "_col")
    logger.info(
        "rag_cascade_start trace_id=%s mode=%s query_len=%d expr=%s top_k=%d dense_w=%.2f sparse_w=%.2f",
        tid, "milvus" if use_milvus else "mock",
        len(query), "yes" if expr else "no", top_k, dense_weight, sparse_weight,
    )
    t0 = time.perf_counter()
    if use_milvus:
        out = _cascade_search_milvus(query, collection, expr, top_k, config,
                                     search_cold, tid, dense_weight, sparse_weight)
    else:
        out = _cascade_search_mock(query, collection, expr, top_k, config, search_cold, tid)
    logger.info("rag_cascade_done trace_id=%s hits=%d top_score=%.4f elapsed_ms=%.0f",
                tid, len(out), out[0].score if out else 0, (time.perf_counter() - t0) * 1000)
    return out


def _encode_query(query: str):
    """将查询编码为稠密向量 + 稀疏向量。"""
    if encode is None:
        return [0.0] * 1024, {}
    result = encode([query])
    dense_vec = result["dense_vecs"][0]
    sparse_vec = sparse_to_milvus_format(result["lexical_weights"][0]) if sparse_to_milvus_format else {}
    return dense_vec, sparse_vec


def _entity_to_chunk(entity: dict, default_partition: str) -> Optional[Chunk]:
    """将 hybrid_search 返回的 entity 字段直接构建 Chunk"""
    import json as _json
    chunk_id = entity.get("chunk_id", "")
    if not chunk_id:
        return None
    tags = entity.get("access_tags", "[]")
    if isinstance(tags, str):
        try:
            tags = _json.loads(tags)
        except Exception:
            tags = []
    partition_str = entity.get("partition", default_partition)
    try:
        partition = Partition(partition_str)
    except ValueError:
        partition = Partition.WARM
    return Chunk(
        chunk_id=chunk_id,
        content=entity.get("content", ""),
        parent_id=entity.get("parent_id", chunk_id),
        parent_content=entity.get("parent_content", ""),
        dept_id=entity.get("dept_id", ""),
        access_tags=tags,
        visit_count=entity.get("visit_count", 0),
        like_count=entity.get("like_count", 0),
        dislike_count=entity.get("dislike_count", 0),
        vitality_score=entity.get("vitality_score", 0.5),
        partition=partition,
        last_active_ts=entity.get("last_active_ts", 0),
        created_at=entity.get("created_at", 0),
        source_type=entity.get("source_type", "text"),
        doc_source=entity.get("doc_source", ""),
    )


def _hits_to_results(hits: List[dict], collection, default_partition: str) -> List[ChunkResult]:
    """将 hybrid_search 返回的 hits 转为 ChunkResult 列表。
    直接从 entity 字段构建 Chunk，不再回查 Milvus（消除 N 次串行 RPC）。
    """
    results = []
    for h in hits:
        entity = h.get("entity", {})
        chunk_id = h.get("chunk_id", entity.get("chunk_id", ""))
        chunk = _entity_to_chunk(entity, default_partition)
        if chunk:
            results.append(ChunkResult(
                chunk_id=chunk_id,
                score=h.get("score", 0.0),
                partition=entity.get("partition", default_partition),
                content=chunk.content,
                chunk=chunk,
            ))
    return results


def _build_expr(user_expr: Optional[str]) -> str:
    """将用户权限过滤条件与 is_parent 过滤合并，只检索 child chunk。"""
    child_filter = "is_parent == 0"
    if user_expr:
        return f"({user_expr}) and {child_filter}"
    return child_filter


def _cascade_search_milvus(
    query: str,
    collection,
    expr: Optional[str],
    top_k: int,
    config: VitalityConfig,
    search_cold: bool,
    trace_id: str,
    dense_weight: float,
    sparse_weight: float,
) -> List[ChunkResult]:
    """稠密+稀疏 RRF 级联检索，只搜 child chunk（is_parent==0）。"""
    dense_vec, sparse_vec = _encode_query(query)
    expr = _build_expr(expr)  # 注入 is_parent 过滤

    all_results: List[ChunkResult] = []

    # Stage 1: Hot
    logger.info("rag_hot_search_start trace_id=%s (hybrid)", trace_id)
    try:
        hits = collection.hybrid_search(
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            partition_names=["hot"],
            top_k=top_k,
            expr=expr,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        all_results = _hits_to_results(hits, collection, "hot")
        top_score = all_results[0].score if all_results else 0.0
        threshold = config.hot_circuit_breaker
        hit = top_score > threshold
        logger.info(
            "rag_hot_search_done trace_id=%s hits=%d top_score=%.4f threshold=%.2f circuit_break=%s",
            trace_id, len(all_results), top_score, threshold, hit,
        )
        if all_results and hit:
            return all_results[:top_k]
        logger.info("rag_hot_below_threshold trace_id=%s falling_back_to_warm", trace_id)
    except Exception as e:
        logger.debug("Hot hybrid search: %s", e)

    # Stage 2: Hot + Warm
    logger.info("rag_warm_search_start trace_id=%s (hybrid)", trace_id)
    try:
        hits = collection.hybrid_search(
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            partition_names=["hot", "warm"],
            top_k=top_k,
            expr=expr,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        all_results = _hits_to_results(hits, collection, "warm")
        all_results = sorted(all_results, key=lambda r: r.score, reverse=True)[:top_k]
        top_score = all_results[0].score if all_results else 0.0
        circuit_break = top_score > config.warm_circuit_breaker
        logger.info(
            "rag_warm_search_done trace_id=%s hits=%d top_score=%.4f circuit_break=%s",
            trace_id, len(all_results), top_score, circuit_break,
        )
        if circuit_break:
            # warm 分数足够高，直接返回，无需搜 cold
            return all_results[:top_k]
        if all_results:
            # warm 有结果但分数较低：额外搜 cold，把两路候选合并送 reranker。
            # 注意：两路原始向量分数基准不同，不能直接比较大小做最终排序，
            # 这里仅做候选池合并（去重），最终排序由 orchestrate.py 中的 reranker 负责。
            logger.info(
                "rag_warm_below_threshold trace_id=%s top_score=%.4f < %.2f, "
                "appending cold candidates for reranker",
                trace_id, top_score, config.warm_circuit_breaker,
            )
    except Exception as e:
        logger.debug("Warm hybrid search: %s", e)

    # Stage 3: Cold
    # 触发条件：warm 无结果（兜底） / warm 分低（补充候选） / 调用方显式要求
    need_cold = search_cold or not all_results or (
        all_results and all_results[0].score <= config.warm_circuit_breaker
    )
    if need_cold:
        logger.info("rag_cold_search_start trace_id=%s search_cold=%s warm_hits=%d",
                    trace_id, search_cold, len(all_results))
        try:
            hits = collection.hybrid_search(
                dense_vec=dense_vec,
                sparse_vec=sparse_vec,
                partition_names=["cold"],
                top_k=top_k,
                expr=expr,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
            )
            cold_results = _hits_to_results(hits, collection, "cold")
            # 合并 warm + cold 候选，按 chunk_id 去重（同一 chunk 可能在两路都命中）
            seen_ids = {r.chunk_id for r in all_results}
            for r in cold_results:
                if r.chunk_id not in seen_ids:
                    all_results.append(r)
                    seen_ids.add(r.chunk_id)
            # 截断到 top_k，向量分数仅用于候选截断，不作为最终排序依据
            # 真正的排序由 orchestrate.py 中的 reranker 负责
            all_results = sorted(all_results, key=lambda r: r.score, reverse=True)[:top_k]
            logger.info("rag_cold_search_done trace_id=%s cold_hits=%d merged_total=%d",
                        trace_id, len(cold_results), len(all_results))
        except Exception as e:
            logger.debug("Cold hybrid search: %s", e)

    return all_results[:top_k]


def _cascade_search_mock(
    query: str,
    collection,
    expr: Optional[str],
    top_k: int,
    config: VitalityConfig,
    search_cold: bool,
    trace_id: str,
) -> List[ChunkResult]:
    """Mock 模式：关键词匹配加分，无真实向量检索。"""
    hot_chunks = collection.query(partition="hot")
    warm_chunks = collection.query(partition="warm")
    chunks = [(c, "hot", 0.85) for c in hot_chunks[:top_k * 2]] + [
        (c, "warm", 0.6) for c in warm_chunks[:top_k * 2]
    ]
    if search_cold:
        cold_chunks = collection.query(partition="cold")
        chunks += [(c, "cold", 0.4) for c in cold_chunks[:top_k * 2]]

    def _extract_terms(text: str) -> List[str]:
        parts = text.replace("？", " ").replace("?", " ").replace("的", " ").split()
        terms = [t for t in parts if len(t) >= 2]
        s = text.replace(" ", "")
        for i in range(len(s) - 1):
            w = s[i:i + 2]
            if len(w) == 2 and w not in terms:
                terms.append(w)
        return terms[:10]

    terms = _extract_terms(query)

    def _score(item):
        c, p, s = item
        bonus = sum(0.1 for t in terms if t in c.content)
        return s + bonus

    chunks = sorted(chunks, key=_score, reverse=True)[:top_k]
    results = [
        ChunkResult(chunk_id=c.chunk_id, score=s, partition=p, content=c.content, chunk=c)
        for c, p, s in chunks
    ]
    top_score = results[0].score if results else 0.0
    logger.info(
        "rag_mock_search_done trace_id=%s hits=%d top_score=%.4f hot_threshold=%.2f",
        trace_id, len(results), top_score, config.hot_circuit_breaker,
    )
    return results
