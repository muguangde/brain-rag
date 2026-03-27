"""
Synthesis Agent：基于检索上下文调用 LLM 生成回答（千问/OpenAI）。
"""
import logging
import time
from typing import List, Tuple

from retrieval.cascade import ChunkResult

logger = logging.getLogger(__name__)


def synthesize_with_llm(
    query: str,
    results: List[ChunkResult],
    max_context_chars: int = 24000,
    max_chars_per_source: int = 8000,
    trace_id: str = "",
) -> Tuple[str, float]:
    """
    使用 LLM 基于检索到的 chunk 生成回答。
    返回 (answer, confidence)。
    """
    from core.llm_config import get_openai_client, load_llm_config

    if not results:
        return "未找到相关知识点。", 0.0

    client = get_openai_client()
    if not client:
        logger.warning("LLM not configured, fallback to concatenation")
        return _fallback_synthesis(results), _calc_confidence(results)

    config = load_llm_config()
    if not config:
        return _fallback_synthesis(results), _calc_confidence(results)

    # 构建上下文：优先用 parent_content（父 chunk 完整上下文），否则用 content
    # 每个来源单独限制长度，确保每个来源都能进入 context
    context_parts = []
    total_len = 0
    for i, r in enumerate(results, 1):
        is_child = r.chunk_id != (r.chunk.parent_id or r.chunk_id)
        ctx = r.chunk.parent_content or r.content
        if is_child and not r.chunk.parent_content:
            logger.warning(
                "rag_llm_source_no_parent_content trace_id=%s source=%d chunk_id=%s parent_id=%s "
                "— 子chunk缺少parent_content，仅用子chunk内容",
                trace_id, i, r.chunk_id[:8], (r.chunk.parent_id or "")[:8],
            )
        raw_len = len(ctx)
        if len(ctx) > max_chars_per_source:
            ctx = ctx[:max_chars_per_source] + "..."
        part = f"[来源{i}] {ctx}"
        logger.info(
            "rag_llm_source trace_id=%s source=%d chunk_id=%s parent_id=%s is_child=%s raw_len=%d used_len=%d total_so_far=%d",
            trace_id, i, r.chunk_id[:8], (r.chunk.parent_id or "")[:8], is_child,
            raw_len, len(ctx), total_len + len(part),
        )
        if total_len + len(part) > max_context_chars:
            logger.warning("rag_llm_source_skipped trace_id=%s source=%d chunk_id=%s total_exceeded", trace_id, i, r.chunk_id[:8])
            break
        context_parts.append(part)
        total_len += len(part)

    if not context_parts:
        logger.warning("rag_llm_no_context trace_id=%s all sources exceeded max_context_chars", trace_id)
        return _fallback_synthesis(results), _calc_confidence(results)

    context = "\n\n".join(context_parts)
    logger.info("rag_llm_context_ready trace_id=%s sources=%d total_chars=%d", trace_id, len(context_parts), total_len)
    prompt = f"""你是一个企业知识库助手。请根据以下检索到的知识片段，回答用户问题。只使用片段中的信息，不要编造。若无法从片段中回答，请说明"未找到相关信息"。

## 检索到的知识片段
{context}

## 用户问题
{query}

## 回答要求
- 用纯文本回答，禁止使用任何 Markdown 格式（不要用 #、**、*、-、`、> 等符号）
- 如需分点说明，用"1. 2. 3."或"首先、其次、最后"等自然语言表达
- 简洁准确，直接回答问题，不要在答案中标注"根据来源X"等溯源说明
- 若涉及金额、日期等，尽量引用原文"""

    t0 = time.perf_counter()
    logger.info("rag_llm_start trace_id=%s model=%s context_sources=%d", trace_id, config.model, len(results))
    logger.info(
        "rag_llm_prompt trace_id=%s prompt_len=%d",
        trace_id, len(prompt),
    )
    try:
        resp = client.chat.completions.create(
            model=config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )
        answer = resp.choices[0].message.content or ""
        elapsed_ms = (time.perf_counter() - t0) * 1000
        confidence = _calc_confidence(results)
        logger.info(
            "rag_llm_done trace_id=%s model=%s answer_len=%d confidence=%.2f elapsed_ms=%.0f",
            trace_id, config.model, len(answer), confidence, elapsed_ms,
        )
        return answer.strip(), confidence
    except Exception as e:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.warning("rag_llm_failed trace_id=%s error=%s elapsed_ms=%.0f fallback", trace_id, e, elapsed_ms)
        return _fallback_synthesis(results), _calc_confidence(results)


def _calc_confidence(results: List[ChunkResult]) -> float:
    """用检索到的 chunk score 做加权平均计算综合置信度。"""
    scores = [r.score for r in results if r.score > 0]
    if not scores:
        return 0.0
    # 以 score 本身为权重做加权平均，分数越高贡献越大
    weighted = sum(s * s for s in scores) / sum(scores)
    return round(min(weighted, 1.0), 4)


def _fallback_synthesis(results: List[ChunkResult]) -> str:
    """无 LLM 时简单拼接，输出纯文本"""
    parts = []
    for i, r in enumerate(results, 1):
        c = r.content[:500] + "..." if len(r.content) > 500 else r.content
        # 去除 Markdown 符号
        import re
        c = re.sub(r"#{1,6}\s+", "", c)
        c = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", c)
        c = re.sub(r"`{1,3}[^`]*`{1,3}", "", c)
        c = re.sub(r"^\s*[-*>]\s+", "", c, flags=re.MULTILINE)
        c = re.sub(r"\n{3,}", "\n\n", c).strip()
        parts.append(f"来源{i}：{c}")
    return "\n\n".join(parts)
