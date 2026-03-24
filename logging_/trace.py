"""
Trace ID generation and full-chain log helpers for hallucination debugging.
"""
import logging
import time
import uuid
from contextvars import ContextVar
from typing import Any, Dict, List, Optional

from logging_.schema import (
    GuardPostLogPayload,
    GuardPreLogPayload,
    HallucinationRiskPayload,
    IntentLogPayload,
    RetrievalLogPayload,
    SynthesisLogPayload,
    to_json,
)

# Context variable for trace_id propagation
_trace_id_ctx: ContextVar[Optional[str]] = ContextVar("trace_id", default=None)


def generate_trace_id() -> str:
    """Generate a unique trace ID for a request."""
    tid = f"tr_{uuid.uuid4().hex[:16]}_{int(time.time() * 1000)}"
    _trace_id_ctx.set(tid)
    return tid


def get_trace_id() -> Optional[str]:
    """Get the current trace ID from context."""
    return _trace_id_ctx.get()


def get_logger(name: str) -> logging.Logger:
    """Get a logger with structured format."""
    return logging.getLogger(name)


def _log(logger: logging.Logger, payload: Any) -> None:
    """Log structured JSON payload."""
    logger.info("TRACE %s", to_json(payload))


def log_intent(
    trace_id: str,
    original_query: str,
    enhanced_queries: List[str],
    intent_type: str = "business",
    logger: Optional[logging.Logger] = None,
) -> None:
    """Log Intent Agent output: intent_type (general|business), original query and enhanced queries."""
    log = logger or get_logger("brain_rag.intent")
    _log(
        log,
        IntentLogPayload(
            trace_id=trace_id,
            original_query=original_query,
            enhanced_queries=enhanced_queries,
            intent_type=intent_type,
        ),
    )


def log_guard_pre(
    trace_id: str,
    user_id: str,
    dept_id: str,
    access_tags: List[str],
    expr: str,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Log Guard Agent (pre) output: user tags and Milvus expr."""
    log = logger or get_logger("brain_rag.guard")
    _log(
        log,
        GuardPreLogPayload(trace_id=trace_id, user_id=user_id, dept_id=dept_id, access_tags=access_tags, expr=expr),
    )


def log_retrieval(
    trace_id: str,
    chunk_ids: List[str],
    scores: List[float],
    partition_counts: Dict[str, int],
    circuit_breaker_hit: bool = False,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Log Retrieval output: chunk IDs, scores, partition distribution."""
    log = logger or get_logger("brain_rag.retrieval")
    _log(
        log,
        RetrievalLogPayload(
            trace_id=trace_id,
            chunk_ids=chunk_ids,
            scores=scores,
            partition_counts=partition_counts,
            circuit_breaker_hit=circuit_breaker_hit,
        ),
    )


def log_guard_post(
    trace_id: str,
    filtered_chunk_ids: List[str],
    filter_reasons: List[str],
    logger: Optional[logging.Logger] = None,
) -> None:
    """Log Guard Agent (post) output: chunks filtered and reasons."""
    log = logger or get_logger("brain_rag.guard")
    _log(log, GuardPostLogPayload(trace_id=trace_id, filtered_chunk_ids=filtered_chunk_ids, filter_reasons=filter_reasons))


def log_synthesis(
    trace_id: str,
    context_chunk_ids: List[str],
    prompt_template_hash: Optional[str] = None,
    llm_output_preview: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Log Synthesis Agent: context chunks, prompt hash, answer preview."""
    log = logger or get_logger("brain_rag.synthesis")
    _log(
        log,
        SynthesisLogPayload(
            trace_id=trace_id,
            context_chunk_ids=context_chunk_ids,
            prompt_template_hash=prompt_template_hash,
            llm_output_preview=llm_output_preview[:200] + "..." if llm_output_preview and len(llm_output_preview) > 200 else llm_output_preview,
        ),
    )


def log_hallucination_risk(
    trace_id: str,
    similarity_score: float,
    risk_level: str = "medium",
    logger: Optional[logging.Logger] = None,
) -> None:
    """Log when answer-context similarity is below threshold (potential hallucination)."""
    log = logger or get_logger("brain_rag.hallucination")
    _log(log, HallucinationRiskPayload(trace_id=trace_id, similarity_score=similarity_score, risk_level=risk_level))
