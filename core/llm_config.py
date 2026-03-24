"""
LLM 配置：从环境变量读取，支持千问（DashScope OpenAI 兼容）、OpenAI。
"""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMConfig:
    """LLM 配置，优先从 .env 读取"""
    provider: str  # "qwen" | "openai"
    api_key: str
    base_url: Optional[str] = None  # 千问: https://dashscope.aliyuncs.com/compatible-mode/v1
    model: str = "qwen-max"
    temperature: float = 0.3
    max_tokens: int = 2048


def _env(key: str, default: str = "") -> str:
    """读取环境变量，去除行内注释（部分 .env 会把 # 后内容算进值）"""
    v = os.environ.get(key, default)
    if "#" in v and not v.strip().startswith("#"):
        v = v.split("#")[0].strip()
    return v


def load_llm_config() -> Optional[LLMConfig]:
    """
    从环境变量加载 LLM 配置。
    千问：DASHSCOPE_API_KEY, QWEN_MODEL, QWEN_BASE_URL
    OpenAI：OPENAI_API_KEY, OPENAI_MODEL, OPENAI_BASE_URL
    """
    # 优先千问
    api_key = _env("DASHSCOPE_API_KEY") or _env("QWEN_API_KEY")
    if api_key:
        return LLMConfig(
            provider="qwen",
            api_key=api_key,
            base_url=_env("QWEN_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            model=_env("QWEN_MODEL") or "qwen-max",
            temperature=float(_env("LLM_TEMPERATURE", "0.3")),
            max_tokens=int(_env("LLM_MAX_TOKENS", "2048")),
        )
    api_key = _env("OPENAI_API_KEY")
    if api_key:
        return LLMConfig(
            provider="openai",
            api_key=api_key,
            base_url=_env("OPENAI_BASE_URL"),
            model=_env("OPENAI_MODEL") or "gpt-4o-mini",
            temperature=float(_env("LLM_TEMPERATURE", "0.3")),
            max_tokens=int(_env("LLM_MAX_TOKENS", "2048")),
        )
    return None


def get_openai_client():
    """返回配置好的 OpenAI 兼容客户端（用于千问/OpenAI）"""
    config = load_llm_config()
    if not config:
        return None
    try:
        from openai import OpenAI
        kwargs = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return OpenAI(**kwargs)
    except ImportError:
        return None
