"""
入库脚本：将 data/output/ 中的文档通过 ETL 流水线写入 Milvus。
已存在的文档（根据 doc_source 字段判断）自动跳过，不重复入库。

支持格式：.md  .txt  .pdf  .docx

用法：
  python -m scripts.ingest_docs                        # 默认入库 data/output/ 下所有支持格式文件
  python -m scripts.ingest_docs --dir some/path        # 指定文档目录
  python -m scripts.ingest_docs --dept research        # 指定部门
  python -m scripts.ingest_docs --tags research,public # 指定访问标签
  python -m scripts.ingest_docs --force                # 强制重新入库（忽略去重）
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {".md", ".txt", ".docx", ".pdf"}


def get_ingested_doc_sources(col) -> set:
    """查询 Milvus 中已入库的 doc_source 集合，用于去重。"""
    try:
        res = col._col.query(
            expr='doc_source != ""',
            output_fields=["doc_source"],
            limit=16384,
        )
        sources = {r["doc_source"] for r in res if r.get("doc_source")}
        logger.info("Milvus 中已入库文档: %s", sorted(sources))
        return sources
    except Exception as e:
        logger.warning("查询已入库文档失败（跳过去重）: %s", e)
        return set()


def main():
    parser = argparse.ArgumentParser(
        description="入库文档到 Milvus（稠密+稀疏双向量，自动去重）\n"
                    f"支持格式：{' '.join(sorted(SUPPORTED_FORMATS))}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dir", "-d",
        default="data/output",
        help="文档目录，默认 data/output",
    )
    parser.add_argument("--dept", default="default", help="部门 ID")
    parser.add_argument("--tags", default="public", help="访问标签，逗号分隔")
    parser.add_argument("--collection", default=None, help="Milvus collection 名称（默认从 .env 读取）")
    parser.add_argument("--force", action="store_true", help="强制重新入库，忽略去重检查")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    doc_dir = root / args.dir
    if not doc_dir.exists():
        logger.error("目录不存在: %s", doc_dir)
        logger.error("请将文档放入 data/output/ 目录，或通过 --dir 指定其他路径")
        sys.exit(1)

    from store.milvus_store import MilvusCollection
    col = MilvusCollection(collection_name=args.collection)

    tags = [t.strip() for t in args.tags.split(",") if t.strip()] or ["public"]

    from etl.pipeline import run_etl_pipeline

    files = sorted(f for f in doc_dir.iterdir() if f.suffix.lower() in SUPPORTED_FORMATS)
    if not files:
        logger.warning(
            "目录 %s 下没有找到可入库文件（支持格式：%s）",
            doc_dir, " ".join(sorted(SUPPORTED_FORMATS)),
        )
        sys.exit(0)

    # 查询已入库文档，用于去重
    ingested = set() if args.force else get_ingested_doc_sources(col)

    pending = [f for f in files if f.name not in ingested]
    skipped = [f for f in files if f.name in ingested]

    if skipped:
        logger.info("跳过已入库文档（%d 个）: %s", len(skipped), [f.name for f in skipped])
    if not pending:
        logger.info("所有文档均已入库，无需操作。使用 --force 可强制重新入库。")
        sys.exit(0)

    logger.info("待入库文档（%d 个）: %s", len(pending), [f.name for f in pending])

    total = 0
    for f in pending:
        logger.info("入库: %s", f.name)
        try:
            n = run_etl_pipeline(
                raw_doc_path=str(f),
                access_tags=tags,
                dept_id=args.dept,
                collection=col,
                source_type="text",
                doc_source=f.name,
            )
            total += n
            logger.info("  -> %d chunks", n)
        except Exception as e:
            logger.error("  -> 失败: %s", e, exc_info=True)

    logger.info("本次共入库 %d 个 chunk（跳过 %d 个已存在文档）", total, len(skipped))


if __name__ == "__main__":
    main()
