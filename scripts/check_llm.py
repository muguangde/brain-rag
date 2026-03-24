#!/usr/bin/env python3
"""检查 .env 中配置的 LLM 能否正常调用"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 加载 .env
_env = ROOT / ".env"
if _env.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(_env)
    except ImportError:
        pass

def main():
    from core.llm_config import load_llm_config, get_openai_client

    print("=" * 50)
    print("LLM 配置检查")
    print("=" * 50)
    config = load_llm_config()
    if not config:
        print("❌ 未检测到 LLM 配置（需 DASHSCOPE_API_KEY 或 OPENAI_API_KEY）")
        return 1
    print(f"✓ provider: {config.provider}")
    print(f"✓ model: {config.model}")
    print(f"✓ base_url: {config.base_url or '(默认)'}")
    print(f"✓ api_key: {config.api_key[:12]}...{config.api_key[-4:]}" if len(config.api_key) > 16 else f"✓ api_key: ***")

    client = get_openai_client()
    if not client:
        print("❌ 无法创建 OpenAI 兼容客户端（检查 openai 包）")
        return 1
    print("\n发起简易调用测试...")
    try:
        resp = client.chat.completions.create(
            model=config.model,
            messages=[{"role": "user", "content": "你好，请回复OK表示连通"}],
            max_tokens=20,
        )
        text = resp.choices[0].message.content if resp.choices else ""
        print(f"✓ 调用成功，响应: {text.strip()[:80]}")
        return 0
    except Exception as e:
        print(f"❌ 调用失败: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
