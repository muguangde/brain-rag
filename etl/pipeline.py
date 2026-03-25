"""
ETL pipeline: parse -> split (parent/child) -> embed (dense+sparse) -> insert to Milvus.
Parent chunks: 文档/章节级；Child chunks: 检索粒度，parent_id 关联父 chunk。
检索命中 child 后通过 parent_id 取 parent_content 喂给汇总 agent。
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.models import Chunk
from etl.embedder import DENSE_DIM, encode, sparse_to_milvus_format
from etl.parser import parse_to_markdown
from etl.splitter import split_parent_child

logger = logging.getLogger(__name__)


def run_etl_pipeline(
    raw_doc_path: str,
    access_tags: List[str],
    dept_id: str,
    collection,
    parent_size: int = 1200,
    parent_overlap: int = 100,
    child_size: int = 400,
    child_overlap: int = 50,
    source_type: str = "text",
    doc_source: str = "",
) -> int:
    """
    Full ETL: parse -> split parent/child -> embed(dense+sparse) -> insert.
    Returns number of chunks inserted (parents + children).
    """
    doc_name = doc_source or Path(raw_doc_path).name
    raw_text = parse_to_markdown(raw_doc_path)
    parent_child_pairs = split_parent_child(
        raw_text,
        parent_size=parent_size,
        parent_overlap=parent_overlap,
        child_size=child_size,
        child_overlap=child_overlap,
    )

    if not parent_child_pairs:
        logger.warning("No chunks produced from %s", raw_doc_path)
        return 0

    texts_to_embed: List[str] = []
    for parent_text, children in parent_child_pairs:
        texts_to_embed.append(parent_text)
        texts_to_embed.extend(children)

    logger.info("Embedding %d texts (parents+children) from %s ...", len(texts_to_embed), doc_name)
    enc = encode(texts_to_embed)
    dense_vectors = enc["dense_vecs"]
    lexical_weights = enc["lexical_weights"]

    def _make_entity(
        chunk_id: str,
        parent_id: str,
        content: str,
        parent_content: str,
        dense_vector,
        sparse_vector,
    ) -> dict:
        return {
            "chunk_id": chunk_id,
            "parent_id": parent_id,
            "content": content[:65535],
            "parent_content": parent_content[:65535],
            "dense_vector": dense_vector,
            "sparse_vector": sparse_vector,
            "dept_id": dept_id,
            "access_tags": access_tags,
            "visit_count": 0,
            "like_count": 0,
            "dislike_count": 0,
            "vitality_score": 0.5,
            "created_at": now,
            "last_active_ts": now,
            "source_type": source_type,
            "doc_source": doc_name,
        }

    now = int(time.time())   # 前移：_make_entity 闭包捕获时已定义
    vec_idx = 0
    batch: List[dict] = []
    count = 0
    BATCH_SIZE = 100  # 每批最多 100 条，避免单次 RPC 过大

    for parent_text, children in parent_child_pairs:
        parent_id = Chunk.make_id()
        parent_entity = _make_entity(
            parent_id, parent_id, parent_text, parent_text,
            dense_vectors[vec_idx], sparse_to_milvus_format(lexical_weights[vec_idx]),
        )
        parent_entity["is_parent"] = 1   # 标记为父 chunk，检索时过滤掉
        batch.append(parent_entity)
        vec_idx += 1
        count += 1

        for child_text in children:
            child_entity = _make_entity(
                Chunk.make_id(), parent_id, child_text, parent_text,
                dense_vectors[vec_idx], sparse_to_milvus_format(lexical_weights[vec_idx]),
            )
            child_entity["is_parent"] = 0  # 子 chunk，参与向量检索
            batch.append(child_entity)
            vec_idx += 1
            count += 1

        # 积攒够一批就 flush，避免内存堆积
        if len(batch) >= BATCH_SIZE:
            collection.insert(batch, partition_name="warm")
            batch.clear()

    if batch:
        collection.insert(batch, partition_name="warm")
    collection.flush()
    logger.info("ETL done: file=%s chunks=%d (parents+children) dept_id=%s", doc_name, count, dept_id)
    return count


def main():
    parser = argparse.ArgumentParser(description="ETL: ingest document into brain_rag")
    parser.add_argument("--file", "-f", required=True, help="Path to PDF/Word/Excel/MD/TXT")
    parser.add_argument("--dept_id", "-d", default="default", help="Department ID")
    parser.add_argument("--tags", "-t", default="public", help="Comma-separated access tags")
    args = parser.parse_args()

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    if not tags:
        tags = ["public"]

    try:
        from store.milvus_store import MilvusCollection
        col = MilvusCollection()
    except Exception as e:
        logger.error("Milvus not available: %s", e)
        sys.exit(1)

    n = run_etl_pipeline(args.file, tags, args.dept_id, col)
    print(f"Ingested {n} chunks from {args.file}")


if __name__ == "__main__":
    main()
