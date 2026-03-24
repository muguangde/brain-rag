"""Two-layer chunking: parent (document/section) -> child (retrieval granularity)."""
from typing import List, Tuple

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False


def split_by_semantic(
    text: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 100,
) -> List[str]:
    """
    Split text into semantic chunks (single-layer, backward compatible).
    """
    return _split_text(text, chunk_size, chunk_overlap)


def _split_text(text: str, size: int, overlap: int) -> List[str]:
    """Internal: split by size and overlap."""
    if not text.strip():
        return []
    if LANGCHAIN_AVAILABLE:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", ".", " ", ""],
        )
        return splitter.split_text(text)
    chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
    return chunks if chunks else ([text] if text.strip() else [])


def split_parent_child(
    text: str,
    parent_size: int = 1200,
    parent_overlap: int = 100,
    child_size: int = 400,
    child_overlap: int = 50,
) -> List[Tuple[str, List[str]]]:
    """
    两层分割：先得 parent chunks（文档/章节），再对每个 parent 细分为 child chunks。
    返回 [(parent_text, [child1, child2, ...]), ...]
    检索用 child，汇总时用 parent 喂给 LLM。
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
