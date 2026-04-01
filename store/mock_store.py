"""
In-memory mock of the Milvus collection.
"""
import time
import uuid
from copy import deepcopy
from typing import Dict, List, Optional

from core.models import Chunk, Partition


class MockMilvusCollection:
    """Thread-unsafe in-memory store. Partitions are plain dicts keyed by chunk_id."""

    def __init__(self):
        self._store: Dict[str, Dict[str, Chunk]] = {
            Partition.HOT.value: {},
            Partition.WARM.value: {},
            Partition.COLD.value: {},
        }
        self._loaded_partitions = {Partition.HOT.value, Partition.WARM.value}

    def insert(self, entities: List[dict], partition_name: str) -> None:
        for e in entities:
            chunk = _dict_to_chunk(e)
            chunk.partition = Partition(partition_name)
            self._store[partition_name][chunk.chunk_id] = chunk

    def delete(self, chunk_id: str, partition: str) -> None:
        self._store[partition].pop(chunk_id, None)

    def upsert_scalar(self, chunk_id: str, partition: str, auto_flush: bool = True, **fields) -> None:
        chunk = self._store[partition].get(chunk_id)
        if chunk is None:
            raise KeyError(f"chunk_id={chunk_id} not found in partition={partition}")
        for k, v in fields.items():
            setattr(chunk, k, v)

    def query(
        self,
        partition: Optional[str] = None,
        expr: Optional[str] = None,
    ) -> List[Chunk]:
        if partition:
            partitions = [partition]
        else:
            partitions = list(self._store.keys())
        results = []
        for p in partitions:
            results.extend(deepcopy(list(self._store[p].values())))
        return results

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        for p in self._store.values():
            if chunk_id in p:
                return deepcopy(p[chunk_id])
        return None

    def find_partition_of(self, chunk_id: str) -> Optional[str]:
        for pname, p in self._store.items():
            if chunk_id in p:
                return pname
        return None

    def flush(self) -> None:
        pass

    def load(self, partition_names: List[str]) -> None:
        self._loaded_partitions = set(partition_names)

    def stats(self) -> dict:
        return {p: len(chunks) for p, chunks in self._store.items()}

    def all_chunks(self, children_only: bool = False) -> List[Chunk]:
        chunks = self.query()
        if children_only:
            return [c for c in chunks if not c.is_parent]
        return chunks

    def migrate(self, chunk: Chunk, target_partition: str, auto_flush: bool = True) -> None:
        """Move single chunk to target partition."""
        src = chunk.partition.value
        if src == target_partition:
            return
        self.delete(chunk.chunk_id, src)
        chunk.partition = Partition(target_partition)
        self.insert([chunk.to_dict()], partition_name=target_partition)

    def migrate_batch(self, migrations: list) -> int:
        """批量迁移: [(chunk_id, src_partition, target_partition), ...]"""
        count = 0
        for cid, src, tgt in migrations:
            if src == tgt:
                continue
            chunk = self._store[src].pop(cid, None)
            if chunk is None:
                continue
            chunk.partition = Partition(tgt)
            self._store[tgt][cid] = chunk
            count += 1
        return count


def _dict_to_chunk(d: dict) -> Chunk:
    return Chunk(
        chunk_id=d.get("chunk_id", str(uuid.uuid4())),
        content=d.get("content", ""),
        parent_id=d.get("parent_id", ""),
        parent_content=d.get("parent_content", ""),
        dept_id=d.get("dept_id", ""),
        access_tags=d.get("access_tags", []),
        visit_count=d.get("visit_count", 0),
        like_count=d.get("like_count", 0),
        dislike_count=d.get("dislike_count", 0),
        vitality_score=d.get("vitality_score", 0.5),
        partition=Partition(d.get("partition", "warm")),
        last_active_ts=d.get("last_active_ts", int(time.time())),
        created_at=d.get("created_at", int(time.time())),
        is_parent=bool(d.get("is_parent", False)),
    )


def build_mock_collection() -> MockMilvusCollection:
    """Generate a realistic dataset covering thermodynamic states."""
    now = int(time.time())
    DAY = 86400

    profiles = [
        ("差旅报销政策_v3", "finance", ["finance", "travel"], 800, 40, 0, 1, "hot"),
        ("差旅报销政策_v2", "finance", ["finance", "travel"], 600, 30, 0, 2, "hot"),
        ("集团薪资发放规定", "hr", ["hr", "salary"], 500, 25, 2, 3, "hot"),
        ("采购审批流程SOP", "purchase", ["purchase", "sop"], 400, 20, 1, 4, "hot"),
        ("IT设备申领规范", "it", ["it", "asset"], 350, 18, 0, 2, "hot"),
        ("费用报销标准_2024", "finance", ["finance"], 150, 10, 0, 3, "warm"),
        ("员工手册第3章", "hr", ["hr", "public"], 120, 8, 1, 5, "warm"),
        ("合同审批权限矩阵", "legal", ["legal", "contract"], 100, 5, 0, 7, "warm"),
        ("安全生产规程", "ops", ["ops", "safety"], 80, 4, 0, 10, "warm"),
        ("供应商准入标准", "purchase", ["purchase"], 60, 3, 0, 12, "warm"),
        ("新员工入职checklist", "hr", ["hr", "public"], 40, 2, 0, 15, "warm"),
        ("会议室预订规则", "admin", ["admin", "public"], 30, 1, 0, 20, "warm"),
        ("绩效考核说明_2023", "hr", ["hr"], 20, 1, 0, 25, "warm"),
        ("差旅报销政策_v1(已废止)", "finance", ["finance", "travel"], 200, 8, 5, 20, "warm"),
        ("2022年年度报告", "finance", ["finance", "archive"], 5, 0, 0, 90, "cold"),
        ("2021年年度报告", "finance", ["finance", "archive"], 3, 0, 0, 120, "cold"),
        ("旧版IT资产盘点表", "it", ["it"], 2, 0, 0, 150, "cold"),
        ("历史供应商名录_2020", "purchase", ["purchase", "archive"], 1, 0, 0, 180, "cold"),
        ("停用OA流程说明", "ops", ["ops"], 1, 0, 1, 200, "cold"),
    ]

    col = MockMilvusCollection()
    parent_id_map: Dict[str, str] = {}

    for label, dept, tags, visits, likes, dislikes, days_ago, init_part in profiles:
        parent_id = parent_id_map.setdefault(label, Chunk.make_id())
        parent_content = f"[完整文档] {label} — 此为父分片，包含完整上下文语义。"

        parent_chunk = Chunk(
            chunk_id=parent_id,
            content=parent_content,
            parent_id=parent_id,
            parent_content=parent_content,
            dept_id=dept,
            access_tags=tags,
            visit_count=visits,
            like_count=likes,
            dislike_count=dislikes,
            vitality_score=0.5,
            partition=Partition(init_part),
            last_active_ts=now - days_ago * DAY,
            created_at=now - (days_ago + 10) * DAY,
            is_parent=True,
        )
        col.insert([parent_chunk.to_dict()], partition_name=init_part)

        for i in range(2):
            chunk = Chunk(
                chunk_id=Chunk.make_id(),
                content=f"[片段{i+1}] {label}：...相关内容节选...",
                parent_id=parent_id,
                parent_content=parent_content,
                dept_id=dept,
                access_tags=tags,
                visit_count=max(0, visits - i * int(visits * 0.3)),
                like_count=max(0, likes - i),
                dislike_count=dislikes,
                vitality_score=0.5,
                partition=Partition(init_part),
                last_active_ts=now - days_ago * DAY,
                created_at=now - (days_ago + 10) * DAY,
                is_parent=False,
            )
            col.insert([chunk.to_dict()], partition_name=init_part)

    return col
