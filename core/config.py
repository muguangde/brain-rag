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
    decay_factor: float = 0.95  # Per-day exponential decay (forgetting rate)

    # --- Score weighting ---
    w_visit: float = 1.0        # Weight for visit_count (search frequency)
    w_like: float = 3.0         # Weight for like_count (explicit positive feedback)
    w_dislike: float = 2.0      # Penalty weight for dislike_count

    # --- Normalization ---
    # Scale factor for sigmoid-like normalization: 1 - exp(-raw / scale)
    # Calibrated so that heavy usage (visits~1000, likes~50) → ~0.90
    normalization_scale: float = 8.0

    # --- Partition migration thresholds (Brain-Pulse) ---
    # Top N% of warm+cold → promote to hot
    promote_percentile: float = 0.10
    # Bottom N% of hot → demote to warm/cold
    demote_percentile: float = 0.20
    # Threshold below which a demoted chunk goes directly to cold (not warm)
    cold_cutoff: float = 0.15

    # --- Cascade search circuit-breaker scores ---
    hot_circuit_breaker: float = 0.90
    warm_circuit_breaker: float = 0.70

    # --- Initial vitality for newly ingested chunks (set by ETL colleague) ---
    initial_vitality: float = 0.50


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
