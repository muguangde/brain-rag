"""
QA 缓存预热脚本：走真实 RAG 链路生成答案，连同 sources 溯源信息写入 Redis。

用法：
  .venv/bin/python scripts/warm_qa_cache.py                   # 默认预热全部 28 题
  .venv/bin/python scripts/warm_qa_cache.py --dry-run         # 只打印不写入
  .venv/bin/python scripts/warm_qa_cache.py --ttl 86400       # 自定义 TTL（秒）
  .venv/bin/python scripts/warm_qa_cache.py --collection xxx  # 指定 Milvus collection
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.orchestrate import orchestrate_query_entry
from store.milvus_store import MilvusCollection
from store.redis_store import get_redis_client, redis_health_check, set_qa_cache
from tests.rag_eval.dataset import ALL_CASES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def warm_all(collection_name: str = None, ttl: int = None, dry_run: bool = False):
    if not dry_run:
        if not redis_health_check():
            logger.error("Redis 连接失败，请检查 .env 中 REDIS_* 配置")
            sys.exit(1)
        logger.info("Redis 连接正常")

    col = MilvusCollection(collection_name) if collection_name else MilvusCollection()
    logger.info("Milvus collection: %s", col._name)
    logger.info("共 %d 道题需要预热", len(ALL_CASES))
    print(f"\n{'='*90}")
    print(f"{'#':>3}  {'case_id':<8}  {'question':<40}  {'answer':<30}  {'srcs':>4}  {'time':>6}")
    print(f"{'='*90}")

    total_time = 0.0
    success = 0

    for i, case in enumerate(ALL_CASES, 1):
        t0 = time.time()
        try:
            resp = orchestrate_query_entry(
                user_query=case.question,
                user_id="default",
                collection=col,
                top_k=5,
                search_cold=False,
            )
            elapsed = time.time() - t0
            total_time += elapsed

            q_short = case.question[:38] + ".." if len(case.question) > 40 else case.question
            a_short = resp.answer[:28] + ".." if len(resp.answer) > 30 else resp.answer
            n_sources = len(resp.sources)

            print(f"{i:>3}  {case.case_id:<8}  {q_short:<40}  {a_short:<30}  {n_sources:>4}  {elapsed:>5.1f}s")

            if not dry_run:
                set_qa_cache(
                    qa_id=case.case_id,
                    question=case.question,
                    answer=resp.answer,
                    sources=resp.sources,
                    confidence=resp.confidence,
                    source="manual",
                    ttl=ttl,
                )
            success += 1

        except Exception as e:
            elapsed = time.time() - t0
            total_time += elapsed
            logger.error("  %s 失败: %s (%.1fs)", case.case_id, e, elapsed)

    print(f"{'='*90}")
    mode = "DRY-RUN" if dry_run else "写入 Redis"
    print(f"\n完成: {success}/{len(ALL_CASES)} 题  |  模式: {mode}  |  总耗时: {total_time:.1f}s")

    if not dry_run:
        r = get_redis_client()
        cached = r.scard("qa_cache:index")
        print(f"Redis qa_cache:index 当前条目: {cached}")


def main():
    parser = argparse.ArgumentParser(description="QA 缓存预热（真实 RAG 链路）")
    parser.add_argument("--collection", type=str, default=None, help="Milvus collection 名称")
    parser.add_argument("--ttl", type=int, default=None, help="缓存 TTL（秒），默认读 .env")
    parser.add_argument("--dry-run", action="store_true", help="只打印不写入 Redis")
    args = parser.parse_args()
    warm_all(collection_name=args.collection, ttl=args.ttl, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
