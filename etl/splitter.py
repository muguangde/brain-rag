"""Two-layer chunking: parent (document/section) -> child (retrieval granularity).

分块策略：
- 分隔符优先级：Markdown 标题 > 空行 > 换行 > 中英文句末标点 > 空格 > 字符
- length_function 使用 token 估算：中文字符按 1.5 倍计，其余按 0.3 倍计（约每词 3 字符）
  BGE-M3 最大输入 8192 token，parent_size=800/child_size=200（token 估算值）较为安全
"""
from typing import List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

# 分隔符按优先级排列：先在语义边界（标题/段落）切，退而求其次才在句中切
_SEPARATORS = [
    # Markdown 标题（整行）
    "\n## ", "\n### ", "\n#### ",
    # 空行（段落边界，最优先的语义切割点）
    "\n\n",
    # 单换行
    "\n",
    # 中文句末标点
    "。", "！", "？", "；",
    # 省略号 / 破折号
    "……", "—",
    # 英文句末标点
    ". ", "! ", "? ",
    # 逗号（退而求其次）
    "，", "、", ", ",
    # 空格 / 最后按字符切
    " ", "",
]


def _token_len(text: str) -> int:
    """
    估算 token 数（无需加载 tokenizer，速度快）。
    中文字符约 1 token/字，英文约每 4 字符 1 token。
    公式：cn * 1.0 + non_cn * 0.25，向上取整加 10% 安全余量。
    """
    cn = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    non_cn = len(text) - cn
    return int((cn + non_cn * 0.25) * 1.1)


def split_by_semantic(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 80,
) -> List[str]:
    """
    Split text into semantic chunks (single-layer, backward compatible).
    chunk_size 单位为估算 token 数（默认 800，对应约 700 中文字或 3200 英文字符）。
    """
    return _split_text(text, chunk_size, chunk_overlap)


def _split_text(text: str, size: int, overlap: int) -> List[str]:
    """Internal: split by estimated token size and overlap."""
    if not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=_token_len,
        separators=_SEPARATORS,
    )
    return splitter.split_text(text)


def split_parent_child(
    text: str,
    parent_size: int = 800,
    parent_overlap: int = 80,
    child_size: int = 200,
    child_overlap: int = 20,
) -> List[Tuple[str, List[str]]]:
    """
    两层分割：先得 parent chunks（文档/章节），再对每个 parent 细分为 child chunks。
    返回 [(parent_text, [child1, child2, ...]), ...]
    检索用 child，汇总时用 parent 喂给 LLM。

    size 单位为估算 token 数（_token_len 函数计算）：
      parent_size=800  ≈ 700 中文字 / 3200 英文字符
      child_size=200   ≈ 180 中文字 / 800 英文字符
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
