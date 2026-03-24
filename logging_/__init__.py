"""
Logging and trace module for hallucination debugging.
"""
from logging_.trace import (
    generate_trace_id,
    log_intent,
    log_guard_post,
    log_guard_pre,
    log_retrieval,
    log_synthesis,
    log_hallucination_risk,
    get_logger,
)

__all__ = [
    "generate_trace_id",
    "log_intent",
    "log_guard_pre",
    "log_guard_post",
    "log_retrieval",
    "log_synthesis",
    "log_hallucination_risk",
    "get_logger",
]
