"""
Cascade search: Hot -> Warm -> Cold，使用稠密+稀疏 RRF 混合检索。
权重：dense 0.7 / sparse 0.3。
"""
import logging
import time
from dataclasses import dataclass
from typing import List, Optional

from core.config import VitalityConfig
from core.models import Chunk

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


def _hits_to_results(hits: List[dict], collection, default_partition: str) -> List[ChunkResult]:
    """将 hybrid_search 返回的 hits 转为 ChunkResult 列表。"""
    results = []
    for h in hits:
        entity = h.get("entity", {})
        chunk_id = h.get("chunk_id", entity.get("chunk_id", ""))
        chunk = collection.get_chunk(chunk_id)
        if chunk:
            results.append(ChunkResult(
                chunk_id=chunk_id,
                score=h.get("score", 0.0),
                partition=entity.get("partition", default_partition),
                content=chunk.content,
                chunk=chunk,
            ))
    return results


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
    """稠密+稀疏 RRF 级联检索。"""
    dense_vec, sparse_vec = _encode_query(query)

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
        hit = top_score > config.warm_circuit_breaker
        logger.info(
            "rag_warm_search_done trace_id=%s hits=%d top_score=%.4f circuit_break=%s",
            trace_id, len(all_results), top_score, hit,
        )
        if all_results and hit:
            return all_results[:top_k]
    except Exception as e:
        logger.debug("Warm hybrid search: %s", e)

    # Stage 3: Cold
    if search_cold or not all_results:
        logger.info("rag_cold_search_start trace_id=%s search_cold=%s no_results=%s",
                     trace_id, search_cold, not all_results)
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
            all_results.extend(cold_results)
            all_results = sorted(all_results, key=lambda r: r.score, reverse=True)[:top_k]
            logger.info("rag_cold_search_done trace_id=%s hits=%d", trace_id, len(all_results))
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
