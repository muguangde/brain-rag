"""
纯建表脚本：创建 Milvus collection（含 dense + sparse 双向量索引）。
不写入任何数据，入库操作由 ingest_docs.py 负责。
用法：
  python -m scripts.init_milvus                     # 默认建表 brain_rag_test
  python -m scripts.init_milvus --collection xxx    # 指定名称
  python -m scripts.init_milvus --drop              # 先删再建（慎用）
"""
import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DENSE_DIM = 1024


def build_schema() -> CollectionSchema:
    fields = [
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="parent_content", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="dept_id", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="partition", dtype=DataType.VARCHAR, max_length=16),
        FieldSchema(name="visit_count", dtype=DataType.INT64),
        FieldSchema(name="like_count", dtype=DataType.FLOAT),
        FieldSchema(name="dislike_count", dtype=DataType.FLOAT),
        FieldSchema(name="vitality_score", dtype=DataType.FLOAT),
        FieldSchema(name="created_at", dtype=DataType.INT64),
        FieldSchema(name="last_active_ts", dtype=DataType.INT64),
        FieldSchema(name="access_tags", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="source_type", dtype=DataType.VARCHAR, max_length=16),
        FieldSchema(name="doc_source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="is_parent", dtype=DataType.INT8),
        FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=DENSE_DIM),
        FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
    ]
    return CollectionSchema(fields=fields, description="Brain-like RAG with hybrid dense+sparse search")


def init_collection(
    host: str = "localhost",
    port: int = 19530,
    collection_name: str = "brain_rag_test",
    drop_existing: bool = False,
    user: str = "",
    password: str = "",
) -> dict:
    kwargs = dict(alias="default", host=host, port=port)
    if user and password:
        kwargs["user"] = user
        kwargs["password"] = password
    connections.connect(**kwargs)
    logger.info("Connected to Milvus %s:%d (auth=%s)", host, port, bool(user))

    if drop_existing and utility.has_collection(collection_name):
        utility.drop_collection(collection_name)
        logger.info("Dropped existing collection '%s'", collection_name)

    if utility.has_collection(collection_name):
        logger.info("Collection '%s' already exists, skip creation", collection_name)
        col = Collection(collection_name)
        col.load()
        return {"collection": collection_name, "status": "exists"}

    schema = build_schema()
    col = Collection(collection_name, schema=schema)

    for p in ["hot", "warm", "cold"]:
        col.create_partition(p)
    logger.info("Created partitions: hot / warm / cold")

    col.create_index("dense_vector", {
        "metric_type": "IP",
        "index_type": "HNSW",
        "params": {"M": 16, "efConstruction": 256},
    })
    logger.info("Created HNSW index on dense_vector")

    col.create_index("sparse_vector", {
        "metric_type": "IP",
        "index_type": "SPARSE_INVERTED_INDEX",
    })
    logger.info("Created SPARSE_INVERTED_INDEX on sparse_vector")

    col.load()
    logger.info("Collection '%s' ready", collection_name)
    return {"collection": collection_name, "status": "created"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="初始化 Milvus collection（纯建表）")
    parser.add_argument("--host", default=os.environ.get("MILVUS_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MILVUS_PORT", "19530")))
    parser.add_argument("--collection", default=os.environ.get("MILVUS_COLLECTION", "brain_rag_test"))
    parser.add_argument("--user", default=os.environ.get("MILVUS_USER", ""))
    parser.add_argument("--password", default=os.environ.get("MILVUS_PASSWORD", ""))
    parser.add_argument("--drop", action="store_true", help="先删再建（清空数据）")
    args = parser.parse_args()

    result = init_collection(
        host=args.host,
        port=args.port,
        collection_name=args.collection,
        drop_existing=args.drop,
        user=args.user,
        password=args.password,
    )
    print(result)
