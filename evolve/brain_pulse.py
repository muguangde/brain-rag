"""
Brain-Pulse: nightly memory consolidation task.
"""
import logging
import time
from typing import List, Optional

from core.config import VitalityConfig
from core.models import Chunk, MigrationReport, Partition
from core.vitality import compute_vitality
from store.milvus_store import MilvusCollection

logger = logging.getLogger(__name__)

CollectionType = MilvusCollection


def brain_pulse_nightly_task(
    collection: CollectionType,
    config: Optional[VitalityConfig] = None,
) -> MigrationReport:
    """Execute one full Brain-Pulse consolidation cycle."""
    if config is None:
        config = VitalityConfig()

    report = MigrationReport()
    t_start = time.time()
    logger.info("Brain-Pulse started.")

    all_chunks: List[Chunk] = collection.all_chunks()

    # 第一阶段：批量重算 vitality_score，全部 upsert 完再统一 flush
    for chunk in all_chunks:
        new_score = compute_vitality(
            visit_count=chunk.visit_count,
            like_count=chunk.like_count,
            last_active_ts=chunk.last_active_ts,
            dislike_count=chunk.dislike_count,
            config=config,
        )
        collection.upsert_scalar(
            chunk_id=chunk.chunk_id,
            partition=chunk.partition.value,
            vitality_score=new_score,
            auto_flush=False,   # 批量场景不每条 flush
        )
        chunk.vitality_score = new_score
        report.score_updated += 1

    # vitality 更新完后统一 flush，再进行分区迁移决策
    collection.flush()

    # 第二阶段：用内存中已更新的分值做迁移决策，省去二次全量拉取
    hot_chunks = [c for c in all_chunks if c.partition == Partition.HOT]
    non_hot = [c for c in all_chunks if c.partition != Partition.HOT]

    hot_sorted = sorted(hot_chunks, key=lambda c: c.vitality_score, reverse=True)
    non_hot_sorted = sorted(non_hot, key=lambda c: c.vitality_score, reverse=True)

    n_promote = max(1, int(len(non_hot_sorted) * config.promote_percentile))
    to_promote = non_hot_sorted[:n_promote]

    promoted_ids: set = set()
    for chunk in to_promote:
        collection.migrate(chunk, Partition.HOT.value, auto_flush=False)
        promoted_ids.add(chunk.chunk_id)
        report.promoted += 1
        logger.debug("Promoted %s (score=%.4f) → hot", chunk.chunk_id[:8], chunk.vitality_score)

    n_demote = max(1, int(len(hot_sorted) * config.demote_percentile))
    to_demote = [c for c in hot_sorted[-n_demote:] if c.chunk_id not in promoted_ids]

    for chunk in to_demote:
        if chunk.vitality_score < config.cold_cutoff:
            collection.migrate(chunk, Partition.COLD.value, auto_flush=False)
            report.demoted_to_cold += 1
            logger.debug("Demoted %s (score=%.4f) → cold", chunk.chunk_id[:8], chunk.vitality_score)
        else:
            collection.migrate(chunk, Partition.WARM.value, auto_flush=False)
            report.demoted_to_warm += 1
            logger.debug("Demoted %s (score=%.4f) → warm", chunk.chunk_id[:8], chunk.vitality_score)

    # 迁移全部完成后统一 flush，再 reload 分区
    collection.flush()
    collection.load(partition_names=["hot", "warm"])

    report.partition_snapshot = collection.stats()
    elapsed = time.time() - t_start
    logger.info(
        "Brain-Pulse done in %.2fs | promoted=%d demoted_warm=%d demoted_cold=%d | %s",
        elapsed, report.promoted, report.demoted_to_warm, report.demoted_to_cold,
        report.partition_snapshot,
    )
    return report
