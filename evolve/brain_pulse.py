"""
Brain-Pulse: nightly memory consolidation task.

日志输出到 logs/brain_pulse.log（自动追加），包含迁移前后分区快照、
每条 promote/demote 明细、vitality_score 统计、耗时等。
"""
import logging
import os
import time
from datetime import datetime
from typing import List, Optional

from core.config import VitalityConfig
from core.models import Chunk, MigrationReport, Partition
from core.vitality import compute_vitality
from store.milvus_store import MilvusCollection

logger = logging.getLogger(__name__)

CollectionType = MilvusCollection

# ── 专用文件日志 ─────────────────────────────────────────────────────────────

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOG_DIR = os.path.join(_ROOT, "logs")
_LOG_FILE = os.path.join(_LOG_DIR, "brain_pulse.log")


def _get_file_logger() -> logging.Logger:
    """获取或创建一个只写 brain_pulse.log 的 Logger（整个进程只初始化一次）。"""
    fl = logging.getLogger("brain_pulse_file")
    if not fl.handlers:
        os.makedirs(_LOG_DIR, exist_ok=True)
        fh = logging.FileHandler(_LOG_FILE, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        fl.addHandler(fh)
        fl.setLevel(logging.DEBUG)
        fl.propagate = False
    return fl


def _log_chunk_table(flog, chunks: List[Chunk], title: str):
    """把 chunk 列表按 partition 分组写入文件日志。"""
    flog.info("┌─ %s (%d chunks) ─┐", title, len(chunks))
    by_part = {"hot": [], "warm": [], "cold": []}
    for c in chunks:
        by_part[c.partition.value].append(c)
    for p in ("hot", "warm", "cold"):
        lst = sorted(by_part[p], key=lambda c: c.vitality_score, reverse=True)
        flog.info("  [%s] %d chunks", p, len(lst))
        for c in lst:
            flog.info(
                "    %s  score=%.4f  visits=%d  likes=%d  dislikes=%d  "
                "last_active=%s  content=%.40s",
                c.chunk_id[:8], c.vitality_score,
                c.visit_count, c.like_count, c.dislike_count,
                datetime.fromtimestamp(c.last_active_ts).strftime("%Y-%m-%d"),
                c.content.replace("\n", " "),
            )
    flog.info("└─ %s ─┘", title)


# ── 核心任务 ─────────────────────────────────────────────────────────────────

def brain_pulse_nightly_task(
    collection: CollectionType,
    config: Optional[VitalityConfig] = None,
) -> MigrationReport:
    """Execute one full Brain-Pulse consolidation cycle."""
    if config is None:
        config = VitalityConfig()

    flog = _get_file_logger()
    report = MigrationReport()
    t_start = time.time()

    flog.info("=" * 72)
    flog.info("Brain-Pulse 夜间任务启动  %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    flog.info("=" * 72)
    logger.info("Brain-Pulse started.")

    # ── 拉取子 chunk（父 chunk 不参与检索/反馈/迁移）─────────────────
    all_children: List[Chunk] = collection.all_chunks(children_only=True)
    flog.info("拉取子 chunk 完成: %d chunks (children_only)", len(all_children))

    stats_before = collection.stats()
    flog.info("迁移前分区统计: hot=%d  warm=%d  cold=%d  total_children=%d",
              stats_before.get("hot", 0), stats_before.get("warm", 0),
              stats_before.get("cold", 0), len(all_children))
    _log_chunk_table(flog, all_children, "迁移前子 chunk 数据")

    # ── 第一阶段：重算 vitality_score ─────────────────────────────────
    t_phase1 = time.time()
    for chunk in all_children:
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
            auto_flush=False,
        )
        chunk.vitality_score = new_score
        report.score_updated += 1

    collection.flush()
    flog.info("第一阶段: vitality_score 重算完成 (%d chunks, %.1fs)",
              report.score_updated, time.time() - t_phase1)

    scores = [c.vitality_score for c in all_children]
    if scores:
        flog.info("  score 统计: min=%.4f  max=%.4f  avg=%.4f  median=%.4f",
                  min(scores), max(scores),
                  sum(scores) / len(scores),
                  sorted(scores)[len(scores) // 2])

    # ── 第二阶段：分区迁移（绝对分数门槛制）────────────────────────
    t_phase2 = time.time()
    hot_chunks  = [c for c in all_children if c.partition == Partition.HOT]
    warm_chunks = [c for c in all_children if c.partition == Partition.WARM]
    cold_chunks = [c for c in all_children if c.partition == Partition.COLD]
    non_hot     = warm_chunks + cold_chunks

    to_promote  = [c for c in non_hot if c.vitality_score >= config.promote_threshold]
    to_demote   = [c for c in hot_chunks if c.vitality_score < config.demote_threshold]
    to_sink     = [c for c in warm_chunks if c.vitality_score < config.cold_cutoff]

    flog.info("第二阶段: 迁移决策 (绝对门槛制)")
    flog.info("  promote_threshold=%.4f  demote_threshold=%.4f  cold_cutoff=%.4f",
              config.promote_threshold, config.demote_threshold, config.cold_cutoff)
    flog.info("  hot=%d  warm=%d  cold=%d  to_promote=%d  to_demote=%d  to_sink=%d",
              len(hot_chunks), len(warm_chunks), len(cold_chunks),
              len(to_promote), len(to_demote), len(to_sink))

    batch_tasks = []

    for chunk in to_promote:
        src = chunk.partition.value
        batch_tasks.append((chunk.chunk_id, src, Partition.HOT.value))
        report.promoted += 1
        flog.info("  ↑ PROMOTE  %s  %s → hot  score=%.4f  visits=%d  likes=%d  "
                  "content=%.40s",
                  chunk.chunk_id[:8], src, chunk.vitality_score,
                  chunk.visit_count, chunk.like_count,
                  chunk.content.replace("\n", " "))

    for chunk in to_demote:
        if chunk.vitality_score < config.cold_cutoff:
            target = Partition.COLD.value
            report.demoted_to_cold += 1
        else:
            target = Partition.WARM.value
            report.demoted_to_warm += 1
        batch_tasks.append((chunk.chunk_id, Partition.HOT.value, target))
        flog.info("  ↓ DEMOTE   %s  hot → %s  score=%.4f  visits=%d  likes=%d  "
                  "content=%.40s",
                  chunk.chunk_id[:8], target, chunk.vitality_score,
                  chunk.visit_count, chunk.like_count,
                  chunk.content.replace("\n", " "))

    for chunk in to_sink:
        if chunk.chunk_id in {cid for cid, _, _ in batch_tasks}:
            continue
        batch_tasks.append((chunk.chunk_id, Partition.WARM.value, Partition.COLD.value))
        report.sunk_to_cold += 1
        flog.info("  ↓ SINK     %s  warm → cold  score=%.4f  visits=%d  likes=%d  "
                  "content=%.40s",
                  chunk.chunk_id[:8], chunk.vitality_score,
                  chunk.visit_count, chunk.like_count,
                  chunk.content.replace("\n", " "))

    if batch_tasks:
        migrated = collection.migrate_batch(batch_tasks)
        flog.info("  migrate_batch 完成: %d/%d chunks 实际迁移", migrated, len(batch_tasks))

    collection.load(partition_names=["hot", "warm"])

    flog.info("第二阶段: 迁移执行完成 (%.1fs)", time.time() - t_phase2)

    # ── 迁移后快照 ────────────────────────────────────────────────────
    report.partition_snapshot = collection.stats()
    elapsed = time.time() - t_start

    flog.info("迁移后分区统计: hot=%d  warm=%d  cold=%d",
              report.partition_snapshot.get("hot", 0),
              report.partition_snapshot.get("warm", 0),
              report.partition_snapshot.get("cold", 0))
    flog.info("-" * 72)
    flog.info("MigrationReport:")
    flog.info("  score_updated  = %d", report.score_updated)
    flog.info("  promoted       = %d  (non-hot → hot)", report.promoted)
    flog.info("  demoted_to_warm= %d  (hot → warm)", report.demoted_to_warm)
    flog.info("  demoted_to_cold= %d  (hot → cold)", report.demoted_to_cold)
    flog.info("  sunk_to_cold   = %d  (warm → cold)", report.sunk_to_cold)
    flog.info("  总耗时         = %.2fs", elapsed)
    flog.info("=" * 72)

    logger.info(
        "Brain-Pulse done in %.2fs | promoted=%d demoted_warm=%d demoted_cold=%d sunk_cold=%d | %s",
        elapsed, report.promoted, report.demoted_to_warm, report.demoted_to_cold, report.sunk_to_cold,
        report.partition_snapshot,
    )
    return report
