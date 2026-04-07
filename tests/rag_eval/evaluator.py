"""
RAG 样本收集器。

调用 orchestrate_query 完整链路 (Intent → Guard → Cascade → Rerank → Dedup → Synthesis)，
将每个 EvalCase 转换为 ragas 所需的四元组：question / answer / contexts / ground_truth。
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)

_PROJECT_ROOT = str(Path(__file__).parent.parent.parent.resolve())
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


MIN_RERANK_SCORE = 0.4  # 与主链路保持一致：过低分数不进入 ragas 评估


def collect_rag_samples(
    cases,
    collection,
    top_k: int = 5,
    search_cold: bool = True,
    use_llm_synthesis: bool = True,
    user_id: str = "default",
) -> Dict[str, list]:
    """
    对每个 EvalCase 走一遍完整 RAG 链路，收集 ragas 评估数据。

    返回 dict 可直接传入 datasets.Dataset.from_dict():
      { "question": [...], "answer": [...], "contexts": [[...], ...], "ground_truth": [...] }
    """
    from agents.orchestrate import orchestrate_query

    questions: List[str] = []
    answers: List[str] = []
    contexts_list: List[List[str]] = []
    ground_truths: List[str] = []

    for i, case in enumerate(cases, 1):
        logger.info("[%d/%d] %s: %s", i, len(cases), case.case_id, case.question[:60])

        try:
            resp = orchestrate_query(
                user_query=case.question,
                user_id=user_id,
                collection=collection,
                top_k=top_k,
                search_cold=search_cold,
                use_rerank=True,
                use_llm_synthesis=use_llm_synthesis,
                skip_qa_cache=True,
            )
            answer = resp.answer
            # 只保留 rerank 分数 >= MIN_RERANK_SCORE 的 source
            contexts = [
                s["parent_content"]
                for s in resp.sources
                if s.get("parent_content") and s.get("score", 0) >= MIN_RERANK_SCORE
            ]
            # 保底：若全部被过滤，保留得分最高的一条
            if not contexts and resp.sources:
                best = max(resp.sources, key=lambda s: s.get("score", 0))
                if best.get("parent_content"):
                    contexts = [best["parent_content"]]
            if not contexts:
                contexts = ["未检索到相关内容"]
        except Exception as e:
            logger.error("orchestrate_query failed for %s: %s", case.case_id, e, exc_info=True)
            answer = "RAG 链路调用失败"
            contexts = ["未检索到相关内容"]

        ground_truth = case.ground_truth
        questions.append(case.question)
        answers.append(answer)
        contexts_list.append(contexts)
        ground_truths.append(ground_truth)

        logger.info(
            "  → answer_len=%d, contexts=%d (score_threshold=%.1f)",
            len(answer), len(contexts), MIN_RERANK_SCORE,
        )

    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    }
