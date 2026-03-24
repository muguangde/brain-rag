"""
Information thermodynamics: vitality score computation.
"""
import math
import time
from typing import Optional

from core.config import VitalityConfig


def compute_vitality(
    visit_count: int,
    like_count: int,
    last_active_ts: int,
    dislike_count: int = 0,
    config: Optional[VitalityConfig] = None,
) -> float:
    """
    Compute the thermodynamic vitality score for a knowledge chunk.
    """
    if config is None:
        config = VitalityConfig()

    now = int(time.time())
    days_elapsed = max(0.0, (now - last_active_ts) / 86400.0)

    order_proxy = (
        config.w_visit * math.log1p(visit_count)
        + config.w_like  * math.log1p(like_count)
        - config.w_dislike * math.log1p(dislike_count)
    )
    order_proxy = max(0.0, order_proxy)

    time_decay = config.decay_factor ** days_elapsed

    if visit_count == 0 and like_count == 0 and dislike_count == 0:
        return config.initial_vitality

    raw = config.T * order_proxy * time_decay
    vitality = 1.0 - math.exp(-raw / config.normalization_scale)

    return round(min(1.0, max(0.0, vitality)), 4)


def score_to_partition_hint(score: float, config: Optional[VitalityConfig] = None) -> str:
    """Suggest a partition based purely on score."""
    if config is None:
        config = VitalityConfig()

    if score >= config.hot_circuit_breaker * 0.8:
        return "hot"
    elif score >= config.cold_cutoff:
        return "warm"
    else:
        return "cold"
