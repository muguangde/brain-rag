"""从文本片段中提取因果三元组（LLM 结构化抽取）。"""
import json
import logging
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)

EXTRACT_SYSTEM = """从文本中提取因果关系三元组，输出严格合法的 JSON 数组：
[{"cause": "实体A", "relation": "关系", "effect": "实体B", "confidence": 0.85}]

relation 只能是：激活、抑制、导致、预防、促进、上调、下调、相关、结合
无因果关系时输出 []，不要输出其他内容。"""


@dataclass
class CausalTriple:
    cause: str
    relation: str
    effect: str
    confidence: float
    source_chunk_id: str = ""


def extract_from_chunks(
    chunk_results: list,
    model_override: Optional[str] = None,
) -> List[CausalTriple]:
    """
    从 cascade_search 返回的 ChunkResult 列表中提取因果三元组。
    复用 orchestrate._call_llm_simple，不重复造 LLM 客户端。
    """
    from agents.orchestrate import _call_llm_simple

    triples: List[CausalTriple] = []
    for cr in chunk_results:
        text = (cr.chunk.parent_content or cr.content)[:3000]
        raw = _call_llm_simple(
            EXTRACT_SYSTEM, text,
            model_override=model_override,
            temperature=0.1,
            max_tokens=512,
            trace_tag="causal_extract",
        )
        if not raw:
            continue
        try:
            items = json.loads(raw)
            for item in items:
                if {"cause", "relation", "effect"} <= item.keys():
                    triples.append(CausalTriple(
                        cause=str(item["cause"]),
                        relation=str(item["relation"]),
                        effect=str(item["effect"]),
                        confidence=float(item.get("confidence", 0.7)),
                        source_chunk_id=cr.chunk_id,
                    ))
        except Exception as e:
            logger.debug(
                "causal_extract_parse_failed chunk=%s error=%s",
                cr.chunk_id[:8], e,
            )

    logger.info(
        "causal_extract_done triples=%d from_chunks=%d",
        len(triples), len(chunk_results),
    )
    return triples
