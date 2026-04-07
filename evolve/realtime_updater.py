"""
Real-time update hooks for visit and feedback events.
"""
import logging
import time
from typing import List

from store.milvus_store import MilvusCollection

logger = logging.getLogger(__name__)

CollectionType = MilvusCollection


def record_visit(collection: CollectionType, chunk_id: str) -> None:
    """Called by Retrieval Agent each time a chunk is returned in a RAG hit."""
    partition = collection.find_partition_of(chunk_id)
    if partition is None:
        raise KeyError(f"chunk_id={chunk_id} not found in any partition")
    chunk = collection.get_chunk(chunk_id)
    collection.upsert_scalar(
        chunk_id=chunk_id,
        partition=partition,
        visit_count=chunk.visit_count + 1,
        last_active_ts=int(time.time()),
    )


def record_feedback(collection: CollectionType, chunk_id: str, positive: bool) -> None:
    """Called when user clicks 👍 (positive=True) or 👎 (positive=False)."""
    partition = collection.find_partition_of(chunk_id)
    if partition is None:
        raise KeyError(f"chunk_id={chunk_id} not found in any partition")
    chunk = collection.get_chunk(chunk_id)
    if positive:
        collection.upsert_scalar(chunk_id=chunk_id, partition=partition, like_count=chunk.like_count + 1.0)
    else:
        collection.upsert_scalar(chunk_id=chunk_id, partition=partition, dislike_count=chunk.dislike_count + 1.0)


def record_answer_feedback(
    collection: CollectionType,
    chunks: List[dict],
    positive: bool,
) -> dict:
    """
    整体回答反馈：根据 rerank 分数计算加权增量，批量更新子 chunk 和父 chunk。

    chunks: [{"chunk_id": "c1", "parent_id": "p1", "score": 0.92}, ...]
    positive: True=点赞, False=点踩

    # v1: 前端回传 chunks（chunk_id, parent_id, score），内部使用无安全风险
    # v1.1 必做项：迁移至 Redis 后端存储，前端改为只传 trace_id
    # deadline: 反馈功能上线后 4 周内，或外部用户接入前（取先到者）
    """
    from evolve.feedback_weight import (
        ChunkFeedbackInput,
        WeightResult,
        compute_feedback_weights,
    )

    inputs = [
        ChunkFeedbackInput(
            chunk_id=c["chunk_id"],
            parent_id=c.get("parent_id", c["chunk_id"]),
            score=c.get("score", 0.0),
        )
        for c in chunks
    ]

    weight_results: List[WeightResult] = compute_feedback_weights(inputs, positive)
    if not weight_results:
        return {"updated": 0, "skipped": 0}

    updated = 0
    skipped = 0
    for wr in weight_results:
        partition = collection.find_partition_of(wr.chunk_id)
        if partition is None:
            logger.warning("record_answer_feedback: chunk_id=%s not found, skip", wr.chunk_id[:8])
            skipped += 1
            continue
        chunk = collection.get_chunk(wr.chunk_id)
        if chunk is None:
            skipped += 1
            continue

        if wr.delta >= 0:
            new_like = chunk.like_count + wr.delta
            collection.upsert_scalar(
                chunk_id=wr.chunk_id,
                partition=partition,
                like_count=new_like,
                last_active_ts=int(time.time()),
                auto_flush=False,
            )
        else:
            new_dislike = chunk.dislike_count + abs(wr.delta)
            collection.upsert_scalar(
                chunk_id=wr.chunk_id,
                partition=partition,
                dislike_count=new_dislike,
                last_active_ts=int(time.time()),
                auto_flush=False,
            )
        updated += 1

    collection.flush()
    logger.info(
        "record_answer_feedback: positive=%s updated=%d skipped=%d",
        positive, updated, skipped,
    )
    return {"updated": updated, "skipped": skipped}


def admin_force_promote(collection: CollectionType, chunk_id: str) -> None:
    """Admin manual override: Push to Hot."""
    _admin_force_move(collection, chunk_id, "hot")


def admin_force_move(collection: CollectionType, chunk_id: str, target_partition: str) -> None:
    """Admin manual override: Move chunk to hot/warm/cold."""
    if target_partition not in ("hot", "warm", "cold"):
        raise ValueError(f"target_partition must be hot/warm/cold, got {target_partition!r}")
    _admin_force_move(collection, chunk_id, target_partition)


def _admin_force_move(collection: CollectionType, chunk_id: str, target_partition: str) -> None:
    """移入目标分区（仅操作单条 chunk）。"""
    chunk = collection.get_chunk(chunk_id)
    if chunk is None:
        raise KeyError(f"chunk_id={chunk_id} not found")
    src_partition = collection.find_partition_of(chunk_id)
    if src_partition == target_partition:
        return
    collection.migrate(chunk, target_partition)


def admin_set_vitality(collection: CollectionType, chunk_id: str, vitality: float) -> None:
    """Admin manual override: adjust vitality score from dashboard."""
    partition = collection.find_partition_of(chunk_id)
    if partition is None:
        raise KeyError(f"chunk_id={chunk_id} not found")
    collection.upsert_scalar(
        chunk_id=chunk_id,
        partition=partition,
        vitality_score=round(min(1.0, max(0.0, vitality)), 4),
    )
