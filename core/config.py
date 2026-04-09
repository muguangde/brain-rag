"""
Tunable parameters for the information thermodynamics system.
Aligns with G(t) = H(t) - T·S(t) from the patent.
"""
import os
from dataclasses import dataclass


@dataclass
class VitalityConfig:
    # --- Thermodynamic parameters ---
    T: float = 1.0              # System temperature: reflects query activity pressure
    decay_factor: float = 0.99  # Per-day exponential decay; half-life ≈ 69 days

    # --- Score weighting ---
    w_visit: float = 1.0        # Weight for visit_count (search frequency)
    w_like: float = 3.0         # Weight for like_count (explicit positive feedback)
    w_dislike: float = 2.0      # Penalty weight for dislike_count

    # --- Normalization ---
    # Scale factor for sigmoid-like normalization: 1 - exp(-raw / scale)
    # Calibrated so that heavy usage (visits~1000, likes~50) → ~0.90
    normalization_scale: float = 8.0

    # --- Partition migration thresholds (Brain-Pulse) ---
    # Score >= promote_threshold → promote to hot
    promote_threshold: float = 0.60
    # Score < demote_threshold → demote out of hot (to warm or cold)
    demote_threshold: float = 0.40
    # Score < cold_cutoff → demote directly to cold (not warm)
    cold_cutoff: float = 0.15

    # --- Cascade search circuit-breaker scores ---
    hot_circuit_breaker: float = 0.90
    warm_circuit_breaker: float = 0.70

    # --- Base vitality for newly ingested / zero-activity chunks ---
    # Blended into score: base_score * time_decay + (1-base_score) * formula
    base_score: float = 0.30

    # --- QA Cache BM25 matching ---
    # 0.25 太宽松，导致大量不相关问题误命中缓存；提高到 0.55 减少 false positive
    qa_cache_bm25_threshold: float = 0.55

    # --- Intent Router / Query Enhancement 使用的轻量模型 ---
    # 独立于 synthesis 主模型（QWEN_MODEL），可选更快更便宜的型号
    intent_model: str = ""


# --- Milvus connection (from env) ---
# 主动加载 .env，确保在模块级变量赋值前环境变量已就绪
try:
    from pathlib import Path as _Path
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(_Path(__file__).resolve().parent.parent / ".env", override=False)
except Exception:
    pass

MILVUS_HOST: str = os.environ.get("MILVUS_HOST", "localhost")
MILVUS_PORT: int = int(os.environ.get("MILVUS_PORT", "19530"))
MILVUS_COLLECTION: str = os.environ.get("MILVUS_COLLECTION", "brain_rag_test")
MILVUS_USER: str = os.environ.get("MILVUS_USER", "")
MILVUS_PASSWORD: str = os.environ.get("MILVUS_PASSWORD", "")

# --- Redis connection (from env) ---
REDIS_HOST: str = os.environ.get("REDIS_HOST", "127.0.0.1")
REDIS_PORT: int = int(os.environ.get("REDIS_PORT", "6379"))
REDIS_PASSWORD: str = os.environ.get("REDIS_PASSWORD", "")
REDIS_DB: int = int(os.environ.get("REDIS_DB", "0"))
QA_CACHE_TTL: int = int(os.environ.get("QA_CACHE_TTL", "604800"))

# --- Intent Router 轻量模型（from env, 独立于 QWEN_MODEL）---
INTENT_MODEL: str = os.environ.get("INTENT_MODEL", "qwen-plus")
