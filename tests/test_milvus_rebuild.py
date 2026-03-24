"""
向量数据库 rebuild 测试。
- Mock 模式：验证 build_mock_collection 可正常构建
- Milvus 模式（需 Milvus 运行）：验证 init_milvus 可重建 Collection
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class TestMockCollectionRebuild:
    """Mock 存储 rebuild，无需外部依赖"""

    def test_build_mock_collection(self):
        from store.mock_store import build_mock_collection
        col = build_mock_collection()
        assert col is not None
        stats = col.stats()
        assert "hot" in stats and "warm" in stats and "cold" in stats
        total = sum(stats.values())
        assert total > 0

    def test_mock_query_partitions(self, mock_collection):
        hot = mock_collection.query(partition="hot")
        warm = mock_collection.query(partition="warm")
        assert len(hot) >= 0
        assert len(warm) >= 0
        all_chunks = mock_collection.all_chunks()
        assert len(all_chunks) > 0

    def test_mock_contains_travel_content(self, mock_collection):
        """Mock 数据应包含差旅相关 chunk"""
        all_chunks = mock_collection.all_chunks()
        contents = " ".join(c.content for c in all_chunks)
        assert "差旅" in contents or "报销" in contents or "finance" in contents.lower()


def _skip_no_milvus():
    if os.environ.get("MILVUS_HOST", "localhost") != "localhost":
        return True
    try:
        from pymilvus import connections
        connections.connect(alias="default", host="localhost", port=19530)
        connections.disconnect("default")
        return False
    except Exception:
        return True


@pytest.mark.skipif(
    _skip_no_milvus(),
    reason="Milvus not running on localhost:19530",
)
class TestMilvusRebuild:
    """Milvus rebuild，需 Milvus 在 localhost:19530 运行"""

    def test_init_milvus_rebuild(self):
        from scripts.init_milvus import init_and_seed_milvus
        result = init_and_seed_milvus(drop_existing=True)
        assert result["ok"] is True
        assert "stats" in result
        stats = result["stats"]
        assert stats.get("hot", 0) + stats.get("warm", 0) + stats.get("cold", 0) > 0


