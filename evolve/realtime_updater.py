"""
Real-time update hooks for visit and feedback events.
"""
import time

from store.milvus_store import MilvusCollection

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
        collection.upsert_scalar(chunk_id=chunk_id, partition=partition, like_count=chunk.like_count + 1)
    else:
        collection.upsert_scalar(chunk_id=chunk_id, partition=partition, dislike_count=chunk.dislike_count + 1)


def admin_force_promote(collection: CollectionType, chunk_id: str) -> None:
    """Admin manual override: Push to Hot."""
    _admin_force_move(collection, chunk_id, "hot")


def admin_force_move(collection: CollectionType, chunk_id: str, target_partition: str) -> None:
    """Admin manual override: Move chunk to hot/warm/cold."""
    if target_partition not in ("hot", "warm", "cold"):
        raise ValueError(f"target_partition must be hot/warm/cold, got {target_partition!r}")
    _admin_force_move(collection, chunk_id, target_partition)


def _admin_force_move(collection: CollectionType, chunk_id: str, target_partition: str) -> None:
    """移入目标分区。若为父 chunk，则同时迁移其所有子 chunk。"""
    chunk = collection.get_chunk(chunk_id)
    if chunk is None:
        raise KeyError(f"chunk_id={chunk_id} not found")
    src_partition = collection.find_partition_of(chunk_id)
    if src_partition == target_partition:
        return
    collection.migrate(chunk, target_partition)
    if chunk.chunk_id == chunk.parent_id:
        for c in collection.all_chunks():
            if c.parent_id == chunk_id and c.chunk_id != chunk_id:
                collection.migrate(c, target_partition)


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
