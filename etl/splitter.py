"""Two-layer chunking: parent (section) -> child (retrieval granularity).

分块策略：
- split_parent_child_by_heading（推荐）：
    先按 Markdown 所有级别标题严格切出 parent（每个标题独立成块，短节合并到同级前驱），
    再对每个 parent 用 RecursiveCharacterTextSplitter 细分 child。
    解决了 RecursiveCharacterTextSplitter 贪心填充导致多章节混入同一 chunk 的问题。
- split_parent_child（兜底）：纯 RecursiveCharacterTextSplitter，向后兼容。

length_function 使用 token 估算：中文字符约 1 token/字，英文约每 4 字符 1 token。
BGE-M3 最大输入 8192 token，parent 上限 1200 token / child 上限 400 token 较为安全。
"""
import re
from typing import List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

# RecursiveCharacterTextSplitter 分隔符（child 细分时使用）
_SEPARATORS = [
    "\n# ", "\n## ", "\n### ", "\n#### ",
    "\n\n",
    "\n",
    "。", "！", "？", "；",
    "……", "—",
    ". ", "! ", "? ",
    "，", "、", ", ",
    " ", "",
]

# Markdown 标题正则：匹配 # / ## / ### / #### 开头的行
_HEADING_RE = re.compile(r"^(#{1,4})\s+", re.MULTILINE)


def _token_len(text: str) -> int:
    """
    估算 token 数。
    中文字符约 1 token/字，英文约每 4 字符 1 token。
    公式：cn * 1.0 + non_cn * 0.25，向上取整加 10% 安全余量。
    """
    cn = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    non_cn = len(text) - cn
    return int((cn + non_cn * 0.25) * 1.1)


def _split_text(text: str, size: int, overlap: int) -> List[str]:
    """RecursiveCharacterTextSplitter 切割（用于 child 细分）。"""
    if not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=_token_len,
        separators=_SEPARATORS,
    )
    return splitter.split_text(text)


def _merge_short_chunks(chunks: List[str], min_tokens: int) -> List[str]:
    """将过短的 chunk 向前合并到前一个 chunk，避免碎片化。"""
    if not chunks:
        return chunks
    merged: List[str] = []
    for c in chunks:
        if merged and _token_len(c) < min_tokens:
            merged[-1] = merged[-1] + "\n\n" + c
        else:
            merged.append(c)
    return [c for c in merged if c.strip()]


# parent 层和 child 层的 token 阈值
_MIN_PARENT_TOKENS = 100   # 极短碎片合并阈值（第一轮）
_PARENT_FILL_TOKENS = 400  # parent 最小填充目标（第二轮，不够就继续吸收相邻节）
_MIN_CHILD_TOKENS = 50     # child 碎片合并阈值


def _split_by_headings(text: str, parent_max_tokens: int = 1200) -> List[str]:
    """
    按 Markdown 标题严格切割，然后两轮合并：
    1. 碎片合并：极短节（< _MIN_PARENT_TOKENS）向前合并，消除空标题碎片
    2. 填充合并：未达 _PARENT_FILL_TOKENS 的节继续向后吸收相邻节，
       直到达标或加上下一节会超 parent_max_tokens，保证 parent 信息密度
    """
    # 找到所有标题的位置
    boundaries = [m.start() for m in _HEADING_RE.finditer(text)]
    if not boundaries:
        return [text] if text.strip() else []

    # 按标题位置切出各节原始文本
    raw_sections: List[str] = []
    for i, start in enumerate(boundaries):
        end = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
        section = text[start:end].strip()
        if section:
            raw_sections.append(section)

    # 如果首段文字在第一个标题之前（如摘要、前言无标题），单独保留
    pre = text[: boundaries[0]].strip()
    if pre:
        raw_sections.insert(0, pre)

    # 第一轮：碎片合并（极短节向前合并）
    stage1: List[str] = []
    for sec in raw_sections:
        if stage1 and _token_len(sec) < _MIN_PARENT_TOKENS:
            stage1[-1] = stage1[-1] + "\n\n" + sec
        else:
            stage1.append(sec)

    # 第二轮：填充合并（未达 _PARENT_FILL_TOKENS 的节向后吸收，但不超 parent_max_tokens）
    stage2: List[str] = []
    for sec in stage1:
        if (stage2
                and _token_len(stage2[-1]) < _PARENT_FILL_TOKENS
                and _token_len(stage2[-1] + "\n\n" + sec) <= parent_max_tokens):
            stage2[-1] = stage2[-1] + "\n\n" + sec
        else:
            stage2.append(sec)

    return [s for s in stage2 if s.strip()]


def split_by_semantic(
    text: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 100,
) -> List[str]:
    """单层切割（向后兼容）。"""
    return _split_text(text, chunk_size, chunk_overlap)


def split_parent_child_by_heading(
    text: str,
    child_size: int = 400,
    child_overlap: int = 50,
    parent_max_tokens: int = 1200,
) -> List[Tuple[str, List[str]]]:
    """
    按标题严格切 parent，再对每个 parent 细分 child。

    - parent：每个 Markdown 标题独立成块，短节向前合并，超长 parent 进一步切分。
    - child：在 parent 范围内用 RecursiveCharacterTextSplitter 切，不跨 parent 合并。

    返回 [(parent_text, [child1, child2, ...]), ...]
    """
    if not text.strip():
        return []

    sections = _split_by_headings(text, parent_max_tokens=parent_max_tokens)
    result: List[Tuple[str, List[str]]] = []

    for sec in sections:
        # 若某节超出 parent_max_tokens，进一步切分为多个 parent
        if _token_len(sec) > parent_max_tokens:
            sub_parents = _split_text(sec, parent_max_tokens, overlap=0)
        else:
            sub_parents = [sec]

        for parent_text in sub_parents:
            if not parent_text.strip():
                continue
            children = _split_text(parent_text, child_size, child_overlap)
            if not children:
                children = [parent_text]
            children = _merge_short_chunks(children, _MIN_CHILD_TOKENS)
            result.append((parent_text, children))

    # 最终保护：如果某个 parent 只产出了一个极短 child，
    # 把这个 (parent, [child]) 整体合并到前一个 parent
    final: List[Tuple[str, List[str]]] = []
    for parent_text, children in result:
        if (final
                and len(children) == 1
                and _token_len(children[0]) < _MIN_CHILD_TOKENS):
            prev_parent, prev_children = final[-1]
            merged_parent = prev_parent + "\n\n" + parent_text
            if _token_len(merged_parent) <= parent_max_tokens:
                prev_children[-1] = prev_children[-1] + "\n\n" + children[0]
                final[-1] = (merged_parent, prev_children)
                continue
        final.append((parent_text, children))

    return final


def split_parent_child(
    text: str,
    parent_size: int = 1200,
    parent_overlap: int = 100,
    child_size: int = 400,
    child_overlap: int = 50,
) -> List[Tuple[str, List[str]]]:
    """
    兜底方案：纯 RecursiveCharacterTextSplitter 两层切割，向后兼容。
    推荐优先使用 split_parent_child_by_heading。
    """
    if not text.strip():
        return []
    parents = _split_text(text, parent_size, parent_overlap)
    result: List[Tuple[str, List[str]]] = []
    for p in parents:
        if not p.strip():
            continue
        children = _split_text(p, child_size, child_overlap)
        if not children:
            children = [p]
        result.append((p, children))
    return result
