"""
Hugging Face 环境配置：国内镜像 + 项目根目录 models 缓存。
在 import FlagEmbedding/transformers 前调用。
"""
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODELS_DIR = _PROJECT_ROOT / "models"
_INITIALIZED = False


def setup_hf_env() -> None:
    """配置 HF 国内镜像和本地缓存路径（仅首次生效，可被 .env 覆盖）"""
    global _INITIALIZED
    if _INITIALIZED:
        return
    _INITIALIZED = True
    if "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    if "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = str(_MODELS_DIR)
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
