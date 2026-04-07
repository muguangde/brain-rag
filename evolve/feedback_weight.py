"""
Feedback weight allocation for answer-level like/dislike.

Plan B: exponential softmax weighting based on rerank scores.
v1 主干路径: 子 chunk 在 rerank 结果中 + 父 chunk 通过 parent_id 被动关联。
父子共现场景（Future）: 保留 beta_coexist 参数定义，v1 不启用。
"""
import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class FeedbackWeightConfig:
    """反馈权重分配参数。"""
    tau: float = 0.3
    alpha: float = 3.0
    beta_infer: float = 0.5
    # Future: 若检索层允许父 chunk 进入 rerank 结果，启用此路径
    beta_coexist: float = 0.3

    budget_like: float = 1.0
    budget_dislike: float = -1.0


@dataclass
class ChunkFeedbackInput:
    """反馈 API 传入的单个 chunk 信息。"""
    chunk_id: str
    parent_id: str
    score: float


@dataclass
class WeightResult:
    """单个 chunk 的权重计算结果。"""
    chunk_id: str
    delta: float
    is_parent: bool


def compute_feedback_weights(
    chunks: List[ChunkFeedbackInput],
    positive: bool,
    config: Optional[FeedbackWeightConfig] = None,
) -> List[WeightResult]:
    """
    Plan B 权重分配：对通过门控的子 chunk 做 exponential softmax，
    再按 beta_infer 给被动关联的父 chunk 分配增量。

    v1 仅处理"子 chunk 在 rerank + 父 chunk 被动关联"场景。
    """
    if config is None:
        config = FeedbackWeightConfig()

    B = config.budget_like if positive else config.budget_dislike

    qualified = [c for c in chunks if c.score >= config.tau]
    if not qualified:
        logger.info("feedback_weight: no chunk passed gate (tau=%.2f)", config.tau)
        return []

    # --- v1 守卫: 确保所有输入都是子 chunk（不应出现父 chunk 在 rerank 结果中） ---
    # 当前架构下 cascade search 硬编码 is_parent==0，rerank 结果 100% 是子 chunk。
    # 若未来检索层变更导致父 chunk 进入 rerank，此断言将触发，提示需启用 beta_coexist 路径。
    parent_ids = {c.parent_id for c in chunks if c.parent_id}
    chunk_ids = {c.chunk_id for c in chunks}
    coexist_ids = parent_ids & chunk_ids
    assert not coexist_ids, (
        f"[Future] 父子共现检测到: {coexist_ids}。"
        f"当前 v1 不支持此场景，需启用 beta_coexist 路径。"
        f"请参考 docs/反馈权重方案 的边界场景小节。"
    )

    exp_scores = [math.exp(config.alpha * c.score) - 1.0 for c in qualified]
    total = sum(exp_scores)
    if total <= 0:
        total = 1.0

    weights = [e / total for e in exp_scores]

    results: List[WeightResult] = []
    parent_max_abs_delta: Dict[str, float] = {}

    for c, w in zip(qualified, weights):
        delta = B * w
        results.append(WeightResult(chunk_id=c.chunk_id, delta=delta, is_parent=False))

        pid = c.parent_id or c.chunk_id
        if pid != c.chunk_id:
            abs_d = abs(delta)
            if pid not in parent_max_abs_delta or abs_d > parent_max_abs_delta[pid]:
                parent_max_abs_delta[pid] = abs_d

    for pid, max_abs in parent_max_abs_delta.items():
        parent_delta = config.beta_infer * max_abs * (1.0 if positive else -1.0)
        results.append(WeightResult(chunk_id=pid, delta=parent_delta, is_parent=True))

    logger.info(
        "feedback_weight: positive=%s qualified=%d/%d results=%d",
        positive, len(qualified), len(chunks), len(results),
    )
    return results
