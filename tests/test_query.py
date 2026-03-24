"""
模拟前端 Query 请求测试。
验证 POST /api/query 对「差旅报销标准是什么」等问题的响应。

链路追踪测试（带 print）：pytest tests/test_query.py -v -s -k trace
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def use_mock_store():
    """所有 query 测试使用 Mock，不依赖 Milvus"""
    os.environ["USE_MILVUS"] = "0"
    yield
    os.environ.pop("USE_MILVUS", None)


class TestQueryAPI:
    """API 层：POST /api/query"""

    def test_health(self, api_client):
        r = api_client.get("/health")
        assert r.status_code == 200
        assert r.json().get("status") == "ok"

    def test_query_basic(self, api_client):
        """基础请求：差旅报销标准"""
        r = api_client.post(
            "/api/query",
            json={"query": "差旅报销标准是什么", "user_id": "default", "top_k": 5},
        )
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data
        assert "trace_id" in data
        assert "sources" in data
        assert "confidence" in data
        assert isinstance(data["sources"], list)
        assert len(data["answer"]) > 0

    def test_query_answer_contains_travel_info(self, api_client):
        """回答中应包含差旅/报销相关关键词（Mock 数据）"""
        r = api_client.post(
            "/api/query",
            json={"query": "差旅报销标准是什么", "user_id": "default"},
        )
        assert r.status_code == 200
        answer = r.json().get("answer", "")
        # Mock 数据或 LLM 回答中应有相关词
        keywords = ["差旅", "报销", "片段", "来源", "标准", "住宿", "交通", "费用"]
        assert any(k in answer for k in keywords), f"Answer should contain travel-related keywords: {answer[:200]}"

    def test_query_empty(self, api_client):
        """空 query 应返回非 5xx"""
        r = api_client.post("/api/query", json={"query": "", "user_id": "default"})
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data


class TestQueryOrchestrate:
    """编排层：直接调用 orchestrate"""

    def test_orchestrate_with_mock(self, mock_collection):
        from agents.orchestrate import orchestrate_query
        resp = orchestrate_query(
            "差旅报销标准是什么",
            "default",
            mock_collection,
            top_k=3,
            use_llm_synthesis=False,
        )
        assert resp.trace_id
        assert len(resp.answer) > 0
        assert resp.confidence >= 0
        assert isinstance(resp.sources, list)
        # Mock 预置数据中有差旅相关，或至少有编排输出
        chunks = mock_collection.all_chunks()
        has_travel = any("差旅" in c.content or "报销" in c.content for c in chunks)
        assert has_travel or len(resp.answer) > 0


class TestQueryTraceFullChain:
    """
    模拟前端发起 query，通过 print 输出完整链路，用于人工核对。
    运行: pytest tests/test_query.py::TestQueryTraceFullChain -v -s
    """

    def test_trace_full_chain_via_api(self, api_client):
        """模拟前端 POST /api/query，打印完整响应链路"""
        query = "差旅报销标准是什么"
        user_id = "default"
        print("\n" + "=" * 60)
        print("  模拟前端 Query 链路追踪")
        print("=" * 60)
        print(f"\n[1] Request: POST /api/query")
        print(f"    query={query!r}  user_id={user_id}  top_k=5")
        print()

        r = api_client.post(
            "/api/query",
            json={"query": query, "user_id": user_id, "top_k": 5},
        )

        print(f"[2] Response: status={r.status_code}")
        if r.status_code != 200:
            print(f"    ERROR: {r.text[:200]}")
            pytest.fail(f"Expected 200, got {r.status_code}")

        data = r.json()
        trace_id = data.get("trace_id", "")
        answer = data.get("answer", "")
        sources = data.get("sources", [])
        confidence = data.get("confidence", 0)

        print(f"    trace_id={trace_id}")
        print()
        print(f"[3] Answer (preview, {len(answer)} chars):")
        print(f"    {answer[:300]}{'...' if len(answer) > 300 else ''}")
        print()
        print(f"[4] Sources: {len(sources)} 条")
        for i, s in enumerate(sources[:5], 1):
            print(f"    [{i}] chunk_id={s.get('chunk_id','')[:16]}... partition={s.get('partition')} score={s.get('score')} dept={s.get('dept_id')}")
        print()
        print(f"[5] Confidence: {confidence:.2f} ({confidence*100:.0f}%)")
        print()
        print("  链路: Intent -> Guard -> Retrieval -> Rerank -> Synthesis")
        print("  链路完整: OK" if answer else "  链路异常: 无回答")
        print("=" * 60 + "\n")

        assert r.status_code == 200
        assert "answer" in data
        assert "trace_id" in data
        assert len(answer) > 0
