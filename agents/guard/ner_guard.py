"""
NER 脱敏守卫 —— 正则 + GLiNER 混合实体检测。

检测策略：
  - 结构化敏感信息（手机号/身份证/银行卡/邮箱）: 正则匹配，准确率近 100%
  - 语义实体（人名/地址/组织名）: GLiNER Zero-Shot NER 模型
    模型: urchade/gliner_multi-v2.1 (209M 参数, Apache 2.0)
    纯 CPU 或 GPU 推理均可；当前使用 CPU 避免与 embedding/reranker 争 GPU

脱敏级别：
  - full:    所有实体类型均脱敏
  - partial: 仅脱敏结构化字段（手机号/身份证/银行卡）
  - none:    不做脱敏（默认）
"""
import re
import os
import logging
import threading
from typing import List, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class SensitiveEntity:
    text: str
    label: str      # PERSON / PHONE / IDCARD / EMAIL / BANKCARD / ADDRESS / ORGANIZATION
    start: int
    end: int


DESENSITIZE_LEVELS = {
    "full":    {"PERSON", "PHONE", "IDCARD", "EMAIL", "BANKCARD", "ADDRESS", "ORGANIZATION"},
    "partial": {"PHONE", "IDCARD", "BANKCARD"},
    "none":    set(),
}

# ---------------------------------------------------------------------------
# 正则检测（结构化敏感信息）
# ---------------------------------------------------------------------------

_REGEX_PATTERNS = {
    "PHONE":    re.compile(r"1[3-9]\d{9}"),
    "IDCARD":   re.compile(r"\d{17}[\dXx]"),
    "EMAIL":    re.compile(r"[\w.-]+@[\w.-]+\.\w+"),
    "BANKCARD": re.compile(r"\d{16,19}"),
}

# ---------------------------------------------------------------------------
# 脱敏 mask 映射
# ---------------------------------------------------------------------------

_MASK_MAP = {
    "PERSON":       "***",
    "PHONE":        "1****",
    "IDCARD":       "****",
    "EMAIL":        "****@**",
    "BANKCARD":     "****",
    "ADDRESS":      "****",
    "ORGANIZATION": "***",
}

# ---------------------------------------------------------------------------
# GLiNER 模型（Zero-Shot NER）
# ---------------------------------------------------------------------------

_NER_MODEL_NAME = os.environ.get("NER_MODEL", "urchade/gliner_multi-v2.1")
_NER_LABELS = ["person", "location", "organization"]
_NER_THRESHOLD = 0.3

_MODEL_CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models", "hub")

_gliner_model = None
_gliner_lock = threading.Lock()

_GLINER_LABEL_MAP = {
    "person":       "PERSON",
    "location":     "ADDRESS",
    "organization": "ORGANIZATION",
}


def _get_gliner():
    """双检锁懒加载 GLiNER 模型，优先从本地缓存加载，有 GPU 时自动移至 cuda。"""
    global _gliner_model
    if _gliner_model is not None:
        return _gliner_model
    with _gliner_lock:
        if _gliner_model is not None:
            return _gliner_model
        try:
            import torch
            from gliner import GLiNER
            cache_dir = os.path.abspath(_MODEL_CACHE_DIR)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(
                "Loading GLiNER model: %s (cache=%s, device=%s) ...",
                _NER_MODEL_NAME, cache_dir, device,
            )
            os.environ.setdefault("HF_HOME", cache_dir)
            try:
                model = GLiNER.from_pretrained(
                    _NER_MODEL_NAME, cache_dir=cache_dir, local_files_only=True,
                )
            except Exception:
                logger.info("Local cache miss, downloading model from HuggingFace ...")
                model = GLiNER.from_pretrained(
                    _NER_MODEL_NAME, cache_dir=cache_dir,
                )
            model = model.to(device)
            model.predict_entities("warmup test", _NER_LABELS, threshold=_NER_THRESHOLD)
            _gliner_model = model
            logger.info("GLiNER model loaded successfully on %s.", device)
        except Exception:
            logger.exception("Failed to load GLiNER model, NER detection will be regex-only.")
    return _gliner_model


_MIN_ENTITY_LEN = 2


def _jieba_preprocess(text: str) -> Tuple[str, List[int]]:
    """
    用 jieba 分词并插入空格，帮助 DeBERTa tokenizer 识别中文词边界。
    返回 (处理后文本, 字符偏移映射表)。
    映射表: processed_char_index -> original_char_index。
    """
    import jieba
    words = jieba.lcut(text)
    processed_chars: List[str] = []
    offset_map: List[int] = []
    orig_pos = 0
    for i, word in enumerate(words):
        if i > 0:
            processed_chars.append(" ")
            offset_map.append(-1)
        for ch in word:
            processed_chars.append(ch)
            offset_map.append(orig_pos)
            orig_pos += 1
    return "".join(processed_chars), offset_map


def _map_back_offset(offset_map: List[int], proc_start: int, proc_end: int,
                     original_text: str) -> Tuple[int, int]:
    """将 processed 文本的 [proc_start, proc_end) 映射回原始文本偏移。"""
    orig_start = None
    orig_end = None
    for i in range(proc_start, min(proc_end, len(offset_map))):
        if offset_map[i] == -1:
            continue
        if orig_start is None:
            orig_start = offset_map[i]
        orig_end = offset_map[i] + 1
    if orig_start is None:
        return 0, 0
    return orig_start, orig_end


def _detect_ner_entities(text: str) -> List[SensitiveEntity]:
    """
    用 GLiNER 检测语义实体（人名/地址/组织名）。
    中文文本先通过 jieba 分词预处理，改善 DeBERTa tokenizer 的词边界识别。
    """
    model = _get_gliner()
    if model is None:
        return []

    try:
        processed, offset_map = _jieba_preprocess(text)
        raw = model.predict_entities(
            processed, _NER_LABELS, threshold=_NER_THRESHOLD, flat_ner=True,
        )
    except Exception:
        logger.exception("GLiNER predict_entities failed")
        return []

    entities = []
    for ent in raw:
        label = _GLINER_LABEL_MAP.get(ent["label"])
        if label is None:
            continue
        entity_text = ent["text"].replace(" ", "")
        if len(entity_text) < _MIN_ENTITY_LEN:
            continue
        orig_start, orig_end = _map_back_offset(
            offset_map, ent["start"], ent["end"], text,
        )
        if orig_start >= orig_end:
            continue
        entities.append(SensitiveEntity(
            text=entity_text,
            label=label,
            start=orig_start,
            end=orig_end,
        ))
    return entities


# ---------------------------------------------------------------------------
# 混合检测：正则 + NER
# ---------------------------------------------------------------------------

def _ranges_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    return s1 < e2 and s2 < e1


def _detect_entities(text: str) -> List[SensitiveEntity]:
    """
    混合实体检测：
      1. 正则提取结构化实体（PHONE/IDCARD/EMAIL/BANKCARD）
      2. GLiNER 提取语义实体（PERSON/ADDRESS/ORGANIZATION）
      3. 合并去重（NER 结果与正则区间重叠时跳过）
    """
    regex_entities = []
    for label, pattern in _REGEX_PATTERNS.items():
        for m in pattern.finditer(text):
            regex_entities.append(SensitiveEntity(
                text=m.group(), label=label,
                start=m.start(), end=m.end(),
            ))

    ner_entities = _detect_ner_entities(text)

    # 去重：如果 NER 检测到的实体与某个正则实体区间重叠，跳过 NER 结果
    merged = list(regex_entities)
    for ne in ner_entities:
        overlap = any(
            _ranges_overlap(ne.start, ne.end, re_.start, re_.end)
            for re_ in regex_entities
        )
        if not overlap:
            merged.append(ne)

    return merged


# ---------------------------------------------------------------------------
# 脱敏函数
# ---------------------------------------------------------------------------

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
