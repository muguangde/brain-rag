"""
access_tags 后过滤（Layer 2）+ "无权限" vs "未找到" 文案判断。
"""
import logging
from typing import List, Tuple

from .permissions import get_perm
from .ner_guard import desensitize, desensitize_sources

logger = logging.getLogger(__name__)

NO_PERMISSION_MSG = "当前用户无权限查看相关文档，请联系管理员。"


def guard_filter_by_tags(sources: List[dict], user_id: str) -> List[dict]:
    """基于 access_tags 的二次权限过滤。
    文档 access_tags 含 "public" 则所有人可见；
    否则检查用户 access_tags 与文档 access_tags 是否有交集。
    """
    perm = get_perm(user_id)
    if perm["dept_id"] == "*":
        return sources
    user_tags = set(perm.get("access_tags", []))
    return [
        s for s in sources
        if "public" in s.get("access_tags", [])
        or user_tags & set(s.get("access_tags", []))
    ]


def apply_access_guard(
    answer: str,
    sources: List[dict],
    confidence: float,
    user_id: str,
) -> Tuple[str, List[dict], float]:
    """统一后处理：access_tags 过滤 -> 文案判断 -> NER 脱敏 placeholder。
    返回 (answer, sources, confidence)。
    """
    sources_before = len(sources)
    sources = guard_filter_by_tags(sources, user_id)
    sources_after = len(sources)

    if sources_before > 0 and sources_after == 0:
        logger.info(
            "guard_access_denied user_id=%s sources_before=%d all_filtered_by_tags",
            user_id, sources_before,
        )
        answer = NO_PERMISSION_MSG
        confidence = 0.0

    perm = get_perm(user_id)
    ner_level = perm.get("ner_level", "none")
    if ner_level != "none":
        answer, _ = desensitize(answer, level=ner_level)
        sources = desensitize_sources(sources, level=ner_level)

    return answer, sources, confidence
