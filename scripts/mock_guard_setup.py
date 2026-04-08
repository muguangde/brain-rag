"""
Guard PoC 数据准备：将员工手册的所有 chunk 更新为：
  dept_id="public"     — 文档进入公共检索面（所有人均可被 Layer 1 检索到）
  access_tags=["tech"] — 真正的权限控制：只有技术部可见

字段语义规范：
  dept_id    : 文档归属部门 / 决定 Layer 1 Milvus 检索范围
  access_tags: 真正有访问权限的部门列表，Layer 2 Python 后置过滤使用

用法：
  python -m scripts.mock_guard_setup
  python -m scripts.mock_guard_setup --dry-run   # 只查看不修改
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DOC_SOURCE = "艾科智汇员工手册.md"
TARGET_DEPT_ID = "public"
TARGET_ACCESS_TAGS = ["tech"]


def main():
    parser = argparse.ArgumentParser(description="Guard PoC: 更新员工手册 dept_id + access_tags")
    parser.add_argument("--dry-run", action="store_true", help="只查看匹配的 chunk，不做修改")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
    except ImportError:
        pass

    from store.milvus_store import MilvusCollection
    col = MilvusCollection()

    res = col._col.query(
        expr=f'doc_source == "{DOC_SOURCE}"',
        output_fields=["chunk_id", "dept_id", "access_tags", "is_parent", "partition"],
        limit=16384,
    )

    if not res:
        logger.warning("未找到 doc_source=%s 的 chunk，请确认文档已入库", DOC_SOURCE)
        sys.exit(1)

    logger.info("找到 %d 个 chunk（doc_source=%s）", len(res), DOC_SOURCE)
    for r in res[:5]:
        tags = r.get("access_tags", "[]")
        if isinstance(tags, str):
            try:
                tags = json.loads(tags)
            except Exception:
                tags = []
        logger.info("  示例: chunk_id=%s dept_id=%s access_tags=%s is_parent=%s partition=%s",
                     r["chunk_id"][:8], r["dept_id"], tags, r["is_parent"], r["partition"])

    tags_str = json.dumps(TARGET_ACCESS_TAGS, ensure_ascii=False)

    def _needs_update(r):
        if r["dept_id"] != TARGET_DEPT_ID:
            return True
        raw = r.get("access_tags", "[]")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception:
                raw = []
        return raw != TARGET_ACCESS_TAGS

    need_update = [r for r in res if _needs_update(r)]
    logger.info("需要更新的 chunk: %d / %d", len(need_update), len(res))

    if args.dry_run:
        logger.info("[dry-run] 不做修改，退出")
        return

    if not need_update:
        logger.info("所有 chunk 已是目标状态，无需更新")
        return

    updated = 0
    for r in need_update:
        try:
            col.upsert_scalar(
                chunk_id=r["chunk_id"],
                partition=r["partition"],
                dept_id=TARGET_DEPT_ID,
                access_tags=tags_str,
                auto_flush=False,
            )
            updated += 1
        except Exception as e:
            logger.error("更新失败 chunk_id=%s: %s", r["chunk_id"][:8], e)

    col.flush()
    logger.info(
        "更新完成: %d / %d chunk -> dept_id=%s access_tags=%s",
        updated, len(need_update), TARGET_DEPT_ID, TARGET_ACCESS_TAGS,
    )


if __name__ == "__main__":
    main()
