"""BGE-M3 embedding：稠密向量 + 稀疏向量，支持中英文多语言。"""
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Any

try:
    from core.hf_env import setup_hf_env
    setup_hf_env()
except Exception:
    pass

logger = logging.getLogger(__name__)

DENSE_DIM = 1024
_MODEL_ID = "BAAI/bge-m3"
_model = None
_encode_lock = threading.Lock()


def _resolve_model_path() -> str:
    hf_home = Path(os.environ.get("HF_HOME", Path(__file__).resolve().parent.parent / "models"))
    cache_name = _MODEL_ID.replace("/", "--")
    snapshots_dir = hf_home / "hub" / f"models--{cache_name}" / "snapshots"
    if snapshots_dir.exists():
        snapshots = sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        if snapshots:
            return str(snapshots[0])
    return _MODEL_ID


def _get_model():
    global _model
    if _model is not None:
        return _model
    with _encode_lock:
        if _model is not None:
            return _model
        try:
            import torch
            from FlagEmbedding import BGEM3FlagModel
            model_path = _resolve_model_path()
            logger.info("正在加载 embedding 模型 %s ...", model_path)
            use_cuda = torch.cuda.is_available()
            device = "cuda" if use_cuda else "cpu"
            m = BGEM3FlagModel(model_path, use_fp16=use_cuda, device=device)
            m.encode(["warmup"], batch_size=1, max_length=32, return_dense=True, return_sparse=True)
            _model = m
            logger.info("BAAI/bge-m3 加载成功 (device=%s, warmup done)", device)
            return _model
        except Exception as e:
            logger.warning("FlagEmbedding (BGEM3FlagModel) 不可用: %s", e)
            return None


def encode(texts: List[str]) -> Dict[str, Any]:
    """
    编码文本，同时返回稠密向量和稀疏向量。
    返回: {"dense_vecs": [...], "lexical_weights": [...]}
    """
    if not texts:
        return {"dense_vecs": [], "lexical_weights": []}
    model = _get_model()
    if model is None:
        logger.warning("embedding 模型未加载，返回零向量占位（%d 条）", len(texts))
        return {
            "dense_vecs": [[0.0] * DENSE_DIM for _ in texts],
            "lexical_weights": [{} for _ in texts],
        }
    with _encode_lock:
        result = model.encode(texts, batch_size=32, max_length=8192, return_dense=True, return_sparse=True)
    dense_vecs = [list(v) for v in result["dense_vecs"]]
    lexical_weights = result.get("lexical_weights", [{} for _ in texts])
    logger.debug("encode: %d 条文本 -> dense %d 维 + sparse", len(texts), DENSE_DIM)
    return {"dense_vecs": dense_vecs, "lexical_weights": lexical_weights}


def encode_dense(texts: List[str]) -> List[List[float]]:
    """兼容旧接口：只返回稠密向量。"""
    return encode(texts)["dense_vecs"]


def sparse_to_milvus_format(lexical_weights: dict) -> dict:
    """将 FlagEmbedding 的 lexical_weights 转为 Milvus SPARSE_FLOAT_VECTOR 格式。"""
    if not lexical_weights:
        return {}
    return {int(k): float(v) for k, v in lexical_weights.items()}
