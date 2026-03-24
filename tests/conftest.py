"""
Pytest fixtures: Mock collection、API client 等。
"""
import os
import sys

import pytest

# 确保项目根目录在 path 中
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture
def mock_collection():
    """Mock 内存存储，无需 Milvus。"""
    from store.mock_store import build_mock_collection
    return build_mock_collection()


@pytest.fixture
def api_client():
    """FastAPI TestClient，用于模拟前端请求。"""
    from fastapi.testclient import TestClient
    from api import state
    os.environ["USE_MILVUS"] = "0"
    state.set_collection(None)  # 重置缓存，确保使用 Mock
    from api.main import app
    return TestClient(app)
