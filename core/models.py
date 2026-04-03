"""
Core data models shared across the thermodynamics module.
Mirrors the Milvus schema defined in the tech spec (section 3.1).
"""
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import List


class Partition(str, Enum):
    HOT = "hot"
    WARM = "warm"
    COLD = "cold"


@dataclass
class Chunk:
    """Represents one knowledge unit — mirrors the Milvus collection schema."""
    chunk_id: str
    content: str
    parent_id: str
    parent_content: str
    dept_id: str
    access_tags: List[str]

    # Thermodynamic state fields
    visit_count: int = 0
    like_count: float = 0.0
    dislike_count: float = 0.0
    vitality_score: float = 0.5
    partition: Partition = Partition.WARM

    # Timestamps (Unix seconds)
    last_active_ts: int = field(default_factory=lambda: int(time.time()))
    created_at: int = field(default_factory=lambda: int(time.time()))

    # 文档来源
    source_type: str = "text"  # "text" | "pdf"
    doc_source: str = ""       # 源文件名

    # is_parent=True 表示父 chunk（仅存内容提供上下文），不参与检索/反馈/迁移
    is_parent: bool = False

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "parent_id": self.parent_id,
            "parent_content": self.parent_content,
            "dept_id": self.dept_id,
            "access_tags": self.access_tags,
            "visit_count": self.visit_count,
            "like_count": self.like_count,
            "dislike_count": self.dislike_count,
            "vitality_score": self.vitality_score,
            "partition": self.partition.value,
            "last_active_ts": self.last_active_ts,
            "created_at": self.created_at,
            "source_type": self.source_type,
            "doc_source": self.doc_source,
            "is_parent": self.is_parent,
        }

    @staticmethod
    def make_id() -> str:
        return str(uuid.uuid4())


@dataclass
class MigrationReport:
    """Summary produced by each Brain-Pulse run."""
    promoted: int = 0          # cold/warm → hot
    demoted_to_warm: int = 0   # hot → warm
    demoted_to_cold: int = 0   # hot → cold
    sunk_to_cold: int = 0      # warm → cold
    score_updated: int = 0
    partition_snapshot: dict = field(default_factory=dict)  # {hot: N, warm: N, cold: N}
