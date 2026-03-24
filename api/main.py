"""
FastAPI entry point for brain-rag.
"""
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# 加载 .env（明确从项目根目录加载）
# 之后 setup_hf_env 中未设置项可被 .env 覆盖
_env_path = _PROJECT_ROOT / ".env"
try:
    from dotenv import load_dotenv
    if _env_path.exists():
        load_dotenv(_env_path)
    else:
        load_dotenv()
except ImportError:
    pass

# Hugging Face：国内镜像 + 模型缓存到根目录 models/
try:
    from core.hf_env import setup_hf_env
    setup_hf_env()
except Exception:
    pass

# 日志配置（写入 logs/）
try:
    from logging_.config import setup_logging
    setup_logging()
except ImportError:
    pass

# Milvus：score/distance 恒为 0 时用 distances 字段回退（须在首次 search 前执行）
try:
    from core.compat import patch_milvus_search_scores
    patch_milvus_search_scores()
except ImportError:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import admin, etl, feedback, query

app = FastAPI(title="企业级类脑 RAG API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(query.router, prefix="/api", tags=["query"])
app.include_router(feedback.router, prefix="/api", tags=["feedback"])
app.include_router(admin.router, prefix="/api/admin", tags=["admin"])
app.include_router(etl.router, prefix="/api/etl", tags=["etl"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.on_event("startup")
def _startup_diagnostics():
    """启动时输出 LLM、Embedding、Reranker 状态，便于排错"""
    import logging
    log = logging.getLogger(__name__)
    # LLM
    try:
        from core.llm_config import load_llm_config
        c = load_llm_config()
        if c:
            log.info("LLM 已配置: provider=%s model=%s", c.provider, c.model)
        else:
            log.warning("LLM 未配置: 请检查 .env 中 DASHSCOPE_API_KEY 或 OPENAI_API_KEY")
    except Exception as e:
        log.warning("LLM 配置检查失败: %s", e)
    # Embedding
    try:
        from etl.embedder import _get_model
        m = _get_model()
        log.info("FlagEmbedding: %s", "可用" if m else "不可用（将用零向量）")
    except Exception as e:
        log.warning("FlagEmbedding 检查失败: %s", e)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
