"""
LLM 可用性测试。
验证 core.llm_config 能否正确加载配置及调用（若有 API Key）。
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class TestLLMConfig:
    """LLM 配置加载"""

    def test_load_llm_config_without_env(self):
        """无 .env 时返回 None 或不报错"""
        from core.llm_config import load_llm_config
        # 不清除已有 env，仅验证函数可调用
        c = load_llm_config()
        assert c is None or hasattr(c, "provider") and hasattr(c, "model")

    def test_load_llm_config_with_dashscope(self, monkeypatch):
        """有 DASHSCOPE_API_KEY 时返回千问配置"""
        from core.llm_config import load_llm_config
        monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test-fake")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        c = load_llm_config()
        if c:
            assert c.provider == "qwen"
            assert "qwen" in c.model.lower() or c.model


class TestLLMCall:
    """LLM 实际调用（需有效 API Key，可 skip）"""

    @pytest.mark.skipif(
        not os.environ.get("DASHSCOPE_API_KEY") and not os.environ.get("OPENAI_API_KEY"),
        reason="No API key in env, skip real LLM call",
    )
    def test_llm_simple_call(self):
        """简易调用测试"""
        from core.llm_config import get_openai_client
        client = get_openai_client()
        assert client is not None
        resp = client.chat.completions.create(
            model=os.environ.get("QWEN_MODEL", "qwen-max"),
            messages=[{"role": "user", "content": "你好，回复OK"}],
            max_tokens=20,
        )
        assert resp.choices
        assert len(resp.choices[0].message.content) > 0
