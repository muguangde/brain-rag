"""
Brain-Pulse 凌晨迁移端到端测试（真实 Milvus + 真实 collection）。

直接将测试文档入库到 .env 中配置的 collection（默认 brain_rag_test_v2），
与已有数据共存，执行夜间任务后观察迁移效果，最后只清理测试文档的 chunk。

三步分段执行，每步结束后可到 Milvus 自行查验：

  步骤 1 —— ingest   ETL 入库测试文档（活跃度通过 upsert 注入）
  步骤 2 —— run      执行 brain_pulse_nightly_task（对整个 collection 生效）
  步骤 3 —— clean    仅删除测试文档产生的 chunk，不影响其他数据

用法：
    .venv/bin/python scripts/test_brain_pulse_e2e.py ingest
    .venv/bin/python scripts/test_brain_pulse_e2e.py run
    .venv/bin/python scripts/test_brain_pulse_e2e.py clean

    # 一键全流程
    .venv/bin/python scripts/test_brain_pulse_e2e.py all

可选参数：
    --doc <path>   测试文档路径（默认 data/output/brain_pulse_test_mock.md）

日志输出：
    控制台 + logs/brain_pulse.log（夜间任务专用日志，含迁移前后明细）
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("brain_pulse_e2e")

DAY = 86400
DOC_SOURCE_TAG = "brain_pulse_test_mock.md"


# ── 工具函数 ─────────────────────────────────────────────────────────────────

def _sep(title: str):
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}")


def _get_col():
    """连接 .env 中配置的真实 collection。"""
    from store.milvus_store import MilvusCollection
    return MilvusCollection()


def _query_test_chunks(col, children_only=False):
    """查询本次测试文档产生的 chunk（通过 doc_source 字段匹配）。
    children_only=True 时只返回子 chunk。
    """
    from core.models import Chunk, Partition
    expr = f'doc_source == "{DOC_SOURCE_TAG}"'
    if children_only:
        expr += ' and is_parent == 0'
    res = col._col.query(
        expr=expr,
        output_fields=[
            "chunk_id", "content", "parent_id", "parent_content",
            "dept_id", "access_tags", "visit_count", "like_count",
            "dislike_count", "vitality_score", "partition",
            "created_at", "last_active_ts", "source_type", "doc_source",
            "is_parent",
        ],
    )
    chunks = []
    for r in res:
        tags = r.get("access_tags", "[]")
        if isinstance(tags, str):
            try:
                tags = json.loads(tags)
            except Exception:
                tags = []
        chunks.append(Chunk(
            chunk_id=r["chunk_id"],
            content=r.get("content", ""),
            parent_id=r.get("parent_id", ""),
            parent_content=r.get("parent_content", ""),
            dept_id=r.get("dept_id", ""),
            access_tags=tags,
            visit_count=r.get("visit_count", 0),
            like_count=r.get("like_count", 0),
            dislike_count=r.get("dislike_count", 0),
            vitality_score=r.get("vitality_score", 0.5),
            partition=Partition(r.get("partition", "warm")),
            last_active_ts=r.get("last_active_ts", 0),
            created_at=r.get("created_at", 0),
            source_type=r.get("source_type", "text"),
            doc_source=r.get("doc_source", ""),
            is_parent=bool(r.get("is_parent", 0)),
        ))
    return chunks


def _print_chunk_table(chunks, col, title: str):
    _sep(title)
    header = (f"{'#':>3s}  {'partition':8s} | {'visits':>6s} | {'likes':>5s} | "
              f"{'dislk':>5s} | {'score':>7s} | {'chunk_id':10s} | content[:50]")
    print(header)
    print("-" * 110)
    for idx, c in enumerate(sorted(chunks, key=lambda x: (-{'hot':3,'warm':2,'cold':1}[x.partition.value], -x.vitality_score)), 1):
        cur_p = col.find_partition_of(c.chunk_id)
        short = c.content.replace("\n", " ")[:50]
        print(f"{idx:>3d}  {cur_p:8s} | {c.visit_count:6d} | {c.like_count:5d} | "
              f"{c.dislike_count:5d} | {c.vitality_score:7.4f} | {c.chunk_id[:10]} | {short}")


# ── 步骤 1：ingest ──────────────────────────────────────────────────────────

def cmd_ingest(args):
    from etl.pipeline import run_etl_pipeline

    doc_path = Path(args.doc)
    if not doc_path.exists():
        logger.error("测试文档不存在: %s", doc_path)
        sys.exit(1)

    col = _get_col()
    coll_name = col._name

    # 检查是否已入库过
    existing = _query_test_chunks(col)
    if existing:
        logger.warning("collection '%s' 中已有 %d 个测试 chunk (doc_source='%s')，先清理再入库",
                       coll_name, len(existing), DOC_SOURCE_TAG)
        _delete_test_chunks(col)

    # ── ETL 入库 ──────────────────────────────────────────────────────
    _sep(f"步骤 1-A  ETL 入库  →  collection: {coll_name}")
    n_chunks = run_etl_pipeline(
        raw_doc_path=str(doc_path),
        access_tags=["test", "public"],
        dept_id="test",
        collection=col,
        source_type="text",
        doc_source=DOC_SOURCE_TAG,
        child_size=200,
        child_overlap=30,
    )
    col.flush()
    col.load(partition_names=["hot", "warm", "cold"])

    test_chunks = _query_test_chunks(col, children_only=True)
    logger.info("ETL 完成: %d 个 chunk 入库到 warm 分区 (其中 %d 个子 chunk)", n_chunks, len(test_chunks))
    print(f"\n  入库 chunk 数: {n_chunks}")
    print(f"  子 chunk 数: {len(test_chunks)}")
    print(f"  collection 全局统计: {col.stats()}")

    # ── 注入活跃度（只对子 chunk）──────────────────────────────────────
    _sep("步骤 1-B  注入模拟活跃度数据（仅子 chunk）")

    NOW = int(time.time())
    n = len(test_chunks)
    n_hot_target = max(2, int(n * 0.35))
    n_cold_target = max(2, int(n * 0.30))
    n_warm_target = n - n_hot_target - n_cold_target

    hot_group = test_chunks[:n_hot_target]
    warm_group = test_chunks[n_hot_target:n_hot_target + n_warm_target]
    cold_group = test_chunks[n_hot_target + n_warm_target:]

    # 注入活跃度值（全部 chunk 此时仍在 warm 分区）
    injected = 0
    for i, c in enumerate(hot_group):
        if i < len(hot_group) - 2:
            v, lk, dl, da = 500 - i*20, 25 - i, 0, 1 + i
        elif i == len(hot_group) - 2:
            v, lk, dl, da = 50, 3, 0, 30
        else:
            v, lk, dl, da = 3, 0, 2, 180
        col.upsert_scalar(chunk_id=c.chunk_id, partition="warm",
                          visit_count=v, like_count=lk, dislike_count=dl,
                          last_active_ts=NOW - da * DAY, auto_flush=False)
        injected += 1

    for i, c in enumerate(warm_group):
        if i == 0:
            v, lk, dl, da = 600, 35, 0, 1
        else:
            v, lk, dl, da = max(10, 60 - i*5), 3, 0, 10 + i*3
        col.upsert_scalar(chunk_id=c.chunk_id, partition="warm",
                          visit_count=v, like_count=lk, dislike_count=dl,
                          last_active_ts=NOW - da * DAY, auto_flush=False)
        injected += 1

    for i, c in enumerate(cold_group):
        col.upsert_scalar(chunk_id=c.chunk_id, partition="warm",
                          visit_count=0, like_count=0, dislike_count=0,
                          last_active_ts=NOW - (100 + i*30) * DAY, auto_flush=False)
        injected += 1

    col.flush()
    logger.info("活跃度注入完成 (%d chunks)", injected)

    # ── 物理迁移构造初始分区 ──────────────────────────────────────────
    _sep("步骤 1-C  构造初始分区布局 (hot / warm / cold)")
    col.load(partition_names=["hot", "warm", "cold"])

    batch_tasks = []
    for c in hot_group:
        batch_tasks.append((c.chunk_id, "warm", "hot"))
    for c in cold_group:
        batch_tasks.append((c.chunk_id, "warm", "cold"))

    moved = col.migrate_batch(batch_tasks) if batch_tasks else 0
    col.load(partition_names=["hot", "warm", "cold"])
    logger.info("初始分区构造完成: 迁移了 %d 个 chunk", moved)

    # 打印入库后状态（只展示子 chunk）
    test_chunks = _query_test_chunks(col, children_only=True)
    _print_chunk_table(test_chunks, col, f"测试文档子 chunk 状态 (doc_source='{DOC_SOURCE_TAG}')")

    by_part = {}
    for c in test_chunks:
        p = col.find_partition_of(c.chunk_id)
        by_part[p] = by_part.get(p, 0) + 1
    print(f"\n  测试 chunk 分区分布: {by_part}")
    print(f"  collection 全局统计: {col.stats()}")

    print(f"\n  现在可以到 Milvus 查验 collection '{coll_name}'：")
    print(f"    过滤条件: doc_source == \"{DOC_SOURCE_TAG}\"")
    print(f"\n  确认无误后执行下一步:")
    print(f"    .venv/bin/python scripts/test_brain_pulse_e2e.py run")


# ── 步骤 2：run ──────────────────────────────────────────────────────────────

def cmd_run(args):
    from core.config import VitalityConfig
    from evolve.brain_pulse import brain_pulse_nightly_task

    col = _get_col()
    coll_name = col._name

    test_chunks_before = _query_test_chunks(col, children_only=True)
    if not test_chunks_before:
        logger.error("未找到测试子 chunk (doc_source='%s')，请先执行 ingest", DOC_SOURCE_TAG)
        sys.exit(1)

    _print_chunk_table(test_chunks_before, col, f"迁移前 —— 测试子 chunk 状态 ({len(test_chunks_before)} chunks)")
    stats_before = col.stats()
    print(f"\n  迁移前 collection 全局统计: {stats_before}")

    # ── 执行 Brain-Pulse（对整个 collection 生效）────────────────────
    _sep(f"执行 brain_pulse_nightly_task  |  collection: {coll_name}")
    print("  注意：夜间任务对整个 collection 中所有 chunk 生效，不仅限于测试文档")
    print(f"  详细迁移日志将写入: logs/brain_pulse.log\n")

    config = VitalityConfig()
    report = brain_pulse_nightly_task(col, config)

    col.load(partition_names=["hot", "warm", "cold"])

    # 迁移后状态
    test_chunks_after = _query_test_chunks(col, children_only=True)
    _print_chunk_table(test_chunks_after, col, f"迁移后 —— 测试子 chunk 状态 ({len(test_chunks_after)} chunks)")
    stats_after = col.stats()

    _sep("MigrationReport（全 collection）")
    print(f"  score_updated      = {report.score_updated}")
    print(f"  promoted           = {report.promoted}   (non-hot → hot)")
    print(f"  demoted_to_warm    = {report.demoted_to_warm}   (hot → warm)")
    print(f"  demoted_to_cold    = {report.demoted_to_cold}   (hot → cold)")
    print(f"  sunk_to_cold       = {report.sunk_to_cold}   (warm → cold)")
    print(f"  partition_snapshot = {report.partition_snapshot}")
    print(f"\n  collection 统计: before={stats_before}  after={stats_after}")
    print(f"\n  详细迁移明细请查看: logs/brain_pulse.log")

    print(f"\n  现在可以到 Milvus 查验迁移后结果：")
    print(f"    过滤条件: doc_source == \"{DOC_SOURCE_TAG}\"")
    print(f"\n  检查完毕后清理测试数据:")
    print(f"    .venv/bin/python scripts/test_brain_pulse_e2e.py clean")


# ── 步骤 3：clean ────────────────────────────────────────────────────────────

def _delete_test_chunks(col):
    """按 doc_source 在每个分区中批量删除测试 chunk，flush 后重试确保清理干净。"""
    expr = f'doc_source == "{DOC_SOURCE_TAG}"'
    total = 0
    for attempt in range(3):
        found_any = False
        for part in ["_default", "hot", "warm", "cold"]:
            res = col._col.query(expr=expr, partition_names=[part], output_fields=["chunk_id"])
            if res:
                found_any = True
                ids_expr = ", ".join('"' + r["chunk_id"] + '"' for r in res)
                col._col.delete(expr=f"chunk_id in [{ids_expr}]", partition_name=part)
                total += len(res)
                logger.info("delete %d test chunks from partition '%s' (attempt %d)", len(res), part, attempt + 1)
        col._col.flush()
        if not found_any:
            break
        time.sleep(2)
    return total


def cmd_clean(args):
    col = _get_col()
    coll_name = col._name

    _sep(f"步骤 3  清理测试数据  |  collection: {coll_name}")

    test_chunks = _query_test_chunks(col)
    if not test_chunks:
        print(f"  未找到测试 chunk (doc_source='{DOC_SOURCE_TAG}')，无需清理")
        return

    print(f"  即将删除 {len(test_chunks)} 个测试 chunk (doc_source='{DOC_SOURCE_TAG}')")
    deleted = _delete_test_chunks(col)
    col.load(partition_names=["hot", "warm", "cold"])

    logger.info("已删除 %d 个测试 chunk", deleted)
    print(f"  已删除 {deleted} 个测试 chunk")
    print(f"  collection 全局统计: {col.stats()}")

    remaining = _query_test_chunks(col)
    if remaining:
        logger.warning("仍有 %d 个测试 chunk 残留", len(remaining))
    else:
        print(f"  清理验证通过: 测试 chunk 已全部删除")


# ── 入口 ─────────────────────────────────────────────────────────────────────

def build_parser():
    parser = argparse.ArgumentParser(
        prog="test_brain_pulse_e2e.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--doc", default=str(ROOT / "data" / "output" / "brain_pulse_test_mock.md"),
        help="测试文档路径（默认 data/output/brain_pulse_test_mock.md）",
    )

    sub = parser.add_subparsers(dest="cmd", metavar="<命令>")
    sub.add_parser("ingest", help="ETL 入库测试文档 + 注入活跃度 + 构造初始分区")
    sub.add_parser("run",    help="执行 brain_pulse_nightly_task（对整个 collection 生效）")
    sub.add_parser("clean",  help="仅删除测试文档的 chunk，不影响其他数据")
    sub.add_parser("all",    help="依次执行 ingest → run → clean（一键全流程）")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.cmd is None:
        parser.print_help()
        sys.exit(0)

    if args.cmd == "ingest":
        cmd_ingest(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "clean":
        cmd_clean(args)
    elif args.cmd == "all":
        cmd_ingest(args)
        cmd_run(args)
        cmd_clean(args)


if __name__ == "__main__":
    main()
