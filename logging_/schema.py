"""
Structured log field definitions (JSON) for trace events.
"""
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class IntentLogPayload:
    trace_id: str
    original_query: str
    enhanced_queries: List[str]
    intent_type: str = "business"  # "general" | "business"
    stage: str = "intent"


@dataclass
class GuardPreLogPayload:
    trace_id: str
    user_id: str
    dept_id: str
    access_tags: List[str]
    expr: str
    stage: str = "guard_pre"


@dataclass
class RetrievalLogPayload:
    trace_id: str
    chunk_ids: List[str]
    scores: List[float]
    partition_counts: Dict[str, int]
    circuit_breaker_hit: bool
    stage: str = "retrieval"


@dataclass
class GuardPostLogPayload:
    trace_id: str
    filtered_chunk_ids: List[str]
    filter_reasons: List[str]
    stage: str = "guard_post"


@dataclass
class SynthesisLogPayload:
    trace_id: str
    context_chunk_ids: List[str]
    prompt_template_hash: Optional[str] = None
    llm_output_preview: Optional[str] = None
    stage: str = "synthesis"


@dataclass
class HallucinationRiskPayload:
    trace_id: str
    similarity_score: float
    risk_level: str
    stage: str = "hallucination_risk"


def to_json(payload: Any) -> str:
    """Serialize payload to JSON string for logging."""
    if hasattr(payload, "__dataclass_fields__"):
        d = asdict(payload)
    elif isinstance(payload, dict):
        d = payload
    else:
        d = {"payload": str(payload)}

    def _serialize(obj):
        if isinstance(obj, (list, tuple)):
            return [_serialize(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
        return obj

    return json.dumps(_serialize(d), ensure_ascii=False)
