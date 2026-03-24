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
    parent_texts: List[str] = []
    child_texts_per_parent: List[List[str]] = []
    for parent_text, children in parent_child_pairs:
        parent_texts.append(parent_text)
        child_texts_per_parent.append(children)
        texts_to_embed.append(parent_text)
        texts_to_embed.extend(children)

    logger.info("Embedding %d texts (parents+children) from %s ...", len(texts_to_embed), doc_name)
    enc = encode(texts_to_embed)
    dense_vectors = enc["dense_vecs"]
    lexical_weights = enc["lexical_weights"]

    vec_idx = 0
    now = int(time.time())
    count = 0

    for i, (parent_text, children) in enumerate(parent_child_pairs):
        parent_id = Chunk.make_id()
        parent_dense = dense_vectors[vec_idx]
        parent_sparse = sparse_to_milvus_format(lexical_weights[vec_idx])
        vec_idx += 1

        parent_entity = {
            "chunk_id": parent_id,
            "parent_id": parent_id,
            "content": parent_text[:65535],
            "parent_content": parent_text[:65535],
            "dense_vector": parent_dense,
            "sparse_vector": parent_sparse,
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
        collection.insert([parent_entity], partition_name="warm")
        count += 1

        for child_text in children:
            child_dense = dense_vectors[vec_idx]
            child_sparse = sparse_to_milvus_format(lexical_weights[vec_idx])
            vec_idx += 1
            child_id = Chunk.make_id()
            child_entity = {
                "chunk_id": child_id,
                "parent_id": parent_id,
                "content": child_text[:65535],
                "parent_content": parent_text[:65535],
                "dense_vector": child_dense,
                "sparse_vector": child_sparse,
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
            collection.insert([child_entity], partition_name="warm")
            count += 1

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
