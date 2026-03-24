"""
Milvus 向量存储：支持稠密+稀疏向量混合检索（RRF）。
"""
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from pymilvus import (
    AnnSearchRequest,
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    RRFRanker,
    WeightedRanker,
    connections,
    utility,
)

from core.config import MILVUS_COLLECTION, MILVUS_HOST, MILVUS_PASSWORD, MILVUS_PORT, MILVUS_USER
from core.models import Chunk, Partition

logger = logging.getLogger(__name__)

DENSE_DIM = 1024


def _connect():
    try:
        kwargs = dict(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)
        if MILVUS_USER and MILVUS_PASSWORD:
            kwargs["user"] = MILVUS_USER
            kwargs["password"] = MILVUS_PASSWORD
        connections.connect(**kwargs)
    except Exception:
        pass


class MilvusCollection:
    """Milvus 2.4+ collection wrapper with dense+sparse hybrid search."""

    FIELDS = [
        FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
        FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="parent_content", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="dept_id", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="partition", dtype=DataType.VARCHAR, max_length=16),
        FieldSchema(name="visit_count", dtype=DataType.INT64),
        FieldSchema(name="like_count", dtype=DataType.INT64),
        FieldSchema(name="dislike_count", dtype=DataType.INT64),
        FieldSchema(name="vitality_score", dtype=DataType.FLOAT),
        FieldSchema(name="created_at", dtype=DataType.INT64),
        FieldSchema(name="last_active_ts", dtype=DataType.INT64),
        FieldSchema(name="access_tags", dtype=DataType.VARCHAR, max_length=2048),
        FieldSchema(name="source_type", dtype=DataType.VARCHAR, max_length=16),
        FieldSchema(name="doc_source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=DENSE_DIM),
        FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
    ]

    def __init__(self, collection_name: str = None):
        _connect()
        self._name = collection_name or MILVUS_COLLECTION
        if not utility.has_collection(self._name):
            self._create_collection()
        self._col = Collection(self._name)
        self._col.load()
        logger.info("MilvusCollection '%s' loaded", self._name)

    def _create_collection(self):
        schema = CollectionSchema(fields=self.FIELDS, description="Brain-like RAG with hybrid search")
        col = Collection(self._name, schema=schema)
        for p in ["hot", "warm", "cold"]:
            col.create_partition(p)
        col.create_index("dense_vector", {
            "metric_type": "IP", "index_type": "HNSW",
            "params": {"M": 16, "efConstruction": 256},
        })
        col.create_index("sparse_vector", {
            "metric_type": "IP", "index_type": "SPARSE_INVERTED_INDEX",
        })
        logger.info("Created collection '%s' with dense+sparse indexes", self._name)

    def insert(self, entities: List[dict], partition_name: str = "warm"):
        rows = []
        for e in entities:
            tags = e.get("access_tags", [])
            if isinstance(tags, list):
                tags = json.dumps(tags, ensure_ascii=False)
            sparse = e.get("sparse_vector", {})
            if not sparse:
                sparse = {0: 0.0}
            row = {
                "chunk_id": e["chunk_id"],
                "parent_id": e.get("parent_id", e["chunk_id"]),
                "content": e.get("content", "")[:65535],
                "parent_content": e.get("parent_content", "")[:65535],
                "dept_id": e.get("dept_id", ""),
                "partition": partition_name,
                "visit_count": e.get("visit_count", 0),
                "like_count": e.get("like_count", 0),
                "dislike_count": e.get("dislike_count", 0),
                "vitality_score": e.get("vitality_score", 0.5),
                "created_at": e.get("created_at", int(time.time())),
                "last_active_ts": e.get("last_active_ts", int(time.time())),
                "access_tags": tags,
                "source_type": e.get("source_type", "text"),
                "doc_source": e.get("doc_source", ""),
                "dense_vector": e["dense_vector"],
                "sparse_vector": sparse,
            }
            rows.append(row)
        self._col.insert(rows, partition_name=partition_name)

    def flush(self):
        self._col.flush()

    def hybrid_search(
        self,
        dense_vec: List[float],
        sparse_vec: dict,
        partition_names: Optional[List[str]] = None,
        top_k: int = 10,
        expr: Optional[str] = None,
        dense_weight: float = 0.7,
        sparse_weight: float = 0.3,
    ) -> List[dict]:
        """
        稠密+稀疏 RRF 混合检索。
        dense_weight / sparse_weight 控制两路权重。
        """
        dense_req = AnnSearchRequest(
            data=[dense_vec],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"ef": 128}},
            limit=top_k,
            expr=expr,
        )
        if not sparse_vec:
            sparse_vec = {0: 0.0}
        sparse_req = AnnSearchRequest(
            data=[sparse_vec],
            anns_field="sparse_vector",
            param={"metric_type": "IP"},
            limit=top_k,
            expr=expr,
        )

        reranker = WeightedRanker(dense_weight, sparse_weight)

        results = self._col.hybrid_search(
            reqs=[dense_req, sparse_req],
            rerank=reranker,
            limit=top_k,
            partition_names=partition_names,
            output_fields=["chunk_id", "content", "parent_id", "parent_content",
                           "dept_id", "access_tags", "visit_count", "like_count",
                           "dislike_count", "vitality_score", "partition",
                           "created_at", "last_active_ts", "source_type", "doc_source"],
        )
        hits = []
        for result_group in results:
            for h in result_group:
                entity = h.fields if hasattr(h, "fields") else h.entity.fields
                hits.append({
                    "chunk_id": entity.get("chunk_id", h.id),
                    "score": float(h.distance),
                    "entity": entity,
                })
        return hits

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        res = self._col.query(
            expr=f'chunk_id == "{chunk_id}"',
            output_fields=["chunk_id", "content", "parent_id", "parent_content",
                           "dept_id", "access_tags", "visit_count", "like_count",
                           "dislike_count", "vitality_score", "partition",
                           "created_at", "last_active_ts", "source_type", "doc_source"],
        )
        if not res:
            return None
        r = res[0]
        tags = r.get("access_tags", "[]")
        if isinstance(tags, str):
            try:
                tags = json.loads(tags)
            except Exception:
                tags = []
        return Chunk(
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
        )

    def all_chunks(self, batch_size: int = 500) -> list:
        """返回所有 Chunk 对象（分批 query，避免单次拉取过大）。"""
        output_fields = [
            "chunk_id", "content", "parent_id", "parent_content",
            "dept_id", "access_tags", "visit_count", "like_count",
            "dislike_count", "vitality_score", "partition",
            "created_at", "last_active_ts", "source_type", "doc_source",
        ]
        chunks = []
        offset = 0
        while True:
            res = self._col.query(
                expr='chunk_id != ""',
                output_fields=output_fields,
                offset=offset,
                limit=batch_size,
            )
            if not res:
                break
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
                ))
            if len(res) < batch_size:
                break
            offset += batch_size
        return chunks

    def stats(self) -> dict:
        self._col.flush()
        return {p: self._col.partition(p).num_entities for p in ["hot", "warm", "cold"]}

    def upsert_scalar(self, chunk_id: str, partition: str, **kwargs) -> None:
        """
        更新 chunk 的标量字段（visit_count / like_count / dislike_count /
        vitality_score / last_active_ts 等）。
        先查出完整行（含向量），更新指定字段后执行 upsert。
        """
        all_fields = [
            "chunk_id", "parent_id", "content", "parent_content",
            "dept_id", "access_tags", "visit_count", "like_count",
            "dislike_count", "vitality_score", "partition",
            "created_at", "last_active_ts", "source_type", "doc_source",
            "dense_vector", "sparse_vector",
        ]
        res = self._col.query(
            expr=f'chunk_id == "{chunk_id}"',
            output_fields=all_fields,
        )
        if not res:
            logger.warning("upsert_scalar: chunk_id=%s not found, skip", chunk_id)
            return

        row = dict(res[0])
        tags = row.get("access_tags", "[]")
        if isinstance(tags, list):
            row["access_tags"] = json.dumps(tags, ensure_ascii=False)
        sparse = row.get("sparse_vector")
        if not sparse:
            row["sparse_vector"] = {0: 0.0}

        row.update(kwargs)
        row["partition"] = partition

        self._col.upsert([row])
        self._col.flush()

    def find_partition_of(self, chunk_id: str) -> str:
        for p in ["hot", "warm", "cold"]:
            res = self._col.query(
                expr=f'chunk_id == "{chunk_id}"',
                partition_names=[p],
                output_fields=["chunk_id"],
            )
            if res:
                return p
        return "warm"
