"""
NER 脱敏守卫 - Placeholder 实现。
当前所有用户 ner_level="none"，脱敏逻辑不会执行。
后续接入 NER 模型（如 GLiNER / HanLP / LAC）时只需替换 _detect_entities 函数体。

推荐方案：
  - 结构化敏感信息（手机号/身份证/银行卡/邮箱）: 正则，准确率近 100%
  - 语义实体（人名/地址/组织名）: GLiNER (Zero-Shot NER) 或 HanLP
"""
import re
import logging
from typing import List, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SensitiveEntity:
    text: str
    label: str      # PERSON / PHONE / IDCARD / EMAIL / BANKCARD / ADDRESS
    start: int
    end: int


DESENSITIZE_LEVELS = {
    "full":    {"PERSON", "PHONE", "IDCARD", "EMAIL", "BANKCARD", "ADDRESS"},
    "partial": {"PHONE", "IDCARD", "BANKCARD"},
    "none":    set(),
}

_REGEX_PATTERNS = {
    "PHONE":    re.compile(r"1[3-9]\d{9}"),
    "IDCARD":   re.compile(r"\d{17}[\dXx]"),
    "EMAIL":    re.compile(r"[\w.-]+@[\w.-]+\.\w+"),
    "BANKCARD": re.compile(r"\d{16,19}"),
}

_MASK_MAP = {
    "PERSON":   "***",
    "PHONE":    "1****",
    "IDCARD":   "****",
    "EMAIL":    "****@**",
    "BANKCARD": "****",
    "ADDRESS":  "****",
}


def _detect_entities(text: str) -> List[SensitiveEntity]:
    """
    Placeholder: 基于正则的简易实体检测。
    TODO: 替换为 NER 模型（GLiNER / HanLP / LAC / 自训练模型）
    """
    entities = []
    for label, pattern in _REGEX_PATTERNS.items():
        for m in pattern.finditer(text):
            entities.append(SensitiveEntity(
                text=m.group(), label=label,
                start=m.start(), end=m.end(),
            ))
    return entities


def desensitize(text: str, level: str = "full") -> Tuple[str, List[dict]]:
    """对文本做 NER 脱敏，返回 (脱敏后文本, 脱敏记录列表)。"""
    if level == "none" or not text:
        return text, []

    target_labels = DESENSITIZE_LEVELS.get(level, DESENSITIZE_LEVELS["full"])
    entities = _detect_entities(text)
    entities = [e for e in entities if e.label in target_labels]

    if not entities:
        return text, []

    entities.sort(key=lambda e: e.start, reverse=True)
    result = text
    records = []
    for e in entities:
        mask = _MASK_MAP.get(e.label, "****")
        result = result[:e.start] + mask + result[e.end:]
        records.append({"label": e.label, "original_len": len(e.text), "masked": mask})

    logger.info("ner_desensitize entities_found=%d level=%s", len(records), level)
    return result, records


def desensitize_sources(sources: List[dict], level: str = "full") -> List[dict]:
    """对 sources 列表中的 content 和 parent_content 做脱敏。"""
    for s in sources:
        if s.get("content"):
            s["content"], _ = desensitize(s["content"], level)
        if s.get("parent_content"):
            s["parent_content"], _ = desensitize(s["parent_content"], level)
    return sources
