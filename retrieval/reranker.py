"""BGE-Reranker-v2-M3 精排：对 cascade 召回的 chunk 按相关性重新排序。"""
import logging
import os
import threading
from pathlib import Path
from typing import List

from retrieval.cascade import ChunkResult

try:
    from core.hf_env import setup_hf_env
    setup_hf_env()
except Exception:
    pass

logger = logging.getLogger(__name__)

_RERANKER_MODEL_ID = "BAAI/bge-reranker-v2-m3"
_reranker = None
_reranker_lock = threading.Lock()


def _resolve_reranker_path() -> str:
    hf_home = Path(os.environ.get("HF_HOME", Path(__file__).resolve().parent.parent / "models"))
    cache_name = _RERANKER_MODEL_ID.replace("/", "--")
    snapshots_dir = hf_home / "hub" / f"models--{cache_name}" / "snapshots"
    if snapshots_dir.exists():
        snapshots = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        if snapshots:
            return str(snapshots[0])
    return _RERANKER_MODEL_ID


def _get_reranker():
    global _reranker
    if _reranker is not None:
        return _reranker
    with _reranker_lock:
        if _reranker is not None:
            return _reranker
        try:
            import torch
            from FlagEmbedding import FlagReranker
            model_path = _resolve_reranker_path()
            logger.info("正在加载 reranker 模型 %s ...", model_path)
            use_cuda = torch.cuda.is_available()
            device = "cuda" if use_cuda else "cpu"
            m = FlagReranker(model_path, use_fp16=use_cuda, device=device)
            m.compute_score([["warmup", "warmup"]], normalize=True)
            _reranker = m
            logger.info("bge-reranker-v2-m3 加载成功 (device=%s, warmup done)", device)
            return _reranker
        except Exception as e:
            logger.warning("FlagReranker 不可用: %s", e)
            return None


def rerank(query: str, results: List[ChunkResult], top_k: int = 5) -> List[ChunkResult]:
    """
    对 cascade 召回结果做精排，返回按相关性重新排序的 top_k 条。
    若 reranker 不可用则直接返回原始顺序截断到 top_k。
    """
    if not results:
        return results

    model = _get_reranker()
    if model is None:
        logger.warning("reranker 不可用，保持原始顺序")
        return results[:top_k]

    try:
        pairs = [[query, r.chunk.parent_content or r.content] for r in results]
        logger.info(
            "rerank_input query=%r pairs=%d pair_lens=%s",
            query[:60],
            len(pairs),
            [len(p[1]) for p in pairs],
        )
        # FlagReranker 底层 PyTorch 模型不是线程安全的，
        # 子问题并发 rerank 时需要串行化 compute_score 调用。
        with _reranker_lock:
            scores = model.compute_score(pairs, normalize=True)
        if not isinstance(scores, list):
            scores = [float(scores)]
        ranked = sorted(
            zip(results, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        reranked = []
        for chunk_result, score in ranked[:top_k]:
            chunk_result.score = float(score)
            reranked.append(chunk_result)
        logger.info(
            "rerank_output top_k=%d scores=%s chunk_ids=%s",
            len(reranked),
            [round(r.score, 4) for r in reranked],
            [r.chunk_id[:8] for r in reranked],
        )
        return reranked
    except Exception as e:
        logger.warning("rerank compute_score 失败: %s，保持原始顺序", e)
        return results[:top_k]
