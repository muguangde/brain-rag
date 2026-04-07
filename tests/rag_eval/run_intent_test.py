"""
意图路由 + 查询增强 集成测试。

走完整 orchestrate_query 链路，通过 QueryResponse.route_info 验证：
1. intent_router_result 是否正确分类 intent + strategy
2. 对应的增强分支是否被触发（看日志）
3. general 问题是否直接走 LLM 回答而未进入 RAG 检索

用法：
  cd /opt/project/brain-rag
  .venv/bin/python tests/rag_eval/run_intent_test.py
  .venv/bin/python tests/rag_eval/run_intent_test.py --filter general
  .venv/bin/python tests/rag_eval/run_intent_test.py --filter decompose
  .venv/bin/python tests/rag_eval/run_intent_test.py --filter hyde --filter none
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

_ROOT = str(Path(__file__).parent.parent.parent.resolve())
_EVAL = str(Path(__file__).parent.resolve())
for p in [_ROOT, _EVAL]:
    if p not in sys.path:
        sys.path.insert(0, p)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("intent_test")


def parse_args():
    parser = argparse.ArgumentParser(description="意图路由集成测试")
    parser.add_argument(
        "--filter", action="append", default=[],
        help="只测某类 strategy（可多次指定）: general, none, hyde, stepback, decompose",
    )
    parser.add_argument(
        "--route-only", action="store_true",
        help="只测 _classify_intent 路由分类，不走完整 RAG 链路（更快）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from dotenv import load_dotenv
    load_dotenv(Path(_ROOT) / ".env")

    from dataset_intent import (
        ALL_INTENT_CASES, GENERAL_CASES, NONE_CASES,
        HYDE_CASES, STEPBACK_CASES, DECOMPOSE_CASES,
    )

    category_map = {
        "general": GENERAL_CASES,
        "none": NONE_CASES,
        "hyde": HYDE_CASES,
        "stepback": STEPBACK_CASES,
        "decompose": DECOMPOSE_CASES,
    }

    if args.filter:
        cases = []
        for f in args.filter:
            f = f.lower()
            if f in category_map:
                cases.extend(category_map[f])
            else:
                logger.warning("Unknown filter: %s, skipping", f)
        if not cases:
            logger.error("No cases matched filters: %s", args.filter)
            sys.exit(1)
    else:
        cases = ALL_INTENT_CASES

    logger.info("=" * 60)
    logger.info("意图路由测试: %d 个用例", len(cases))
    logger.info("=" * 60)

    if args.route_only:
        _run_route_only(cases)
    else:
        _run_full_pipeline(cases)


def _run_route_only(cases):
    """只调用 _classify_intent，不走完整 RAG 链路。"""
    from agents.orchestrate import _classify_intent

    results = []
    for case in cases:
        t0 = time.perf_counter()
        route = _classify_intent(case.question)
        elapsed = (time.perf_counter() - t0) * 1000

        actual_intent = route.get("intent", "?")
        actual_strategy = route.get("strategy", "?")

        intent_ok = actual_intent == case.expected_intent
        strategy_ok = actual_strategy == case.expected_strategy
        passed = intent_ok and strategy_ok

        results.append({
            "case": case,
            "actual_intent": actual_intent,
            "actual_strategy": actual_strategy,
            "passed": passed,
            "intent_ok": intent_ok,
            "strategy_ok": strategy_ok,
            "elapsed_ms": elapsed,
        })

    _print_results(results, mode="route-only")
    _save_report(results)


def _run_full_pipeline(cases):
    """走完整 orchestrate_query 链路，从 route_info 提取路由结果。"""
    logger.info("连接线上 Milvus...")
    from store.milvus_store import MilvusCollection
    col = MilvusCollection()
    stats = col.stats()
    logger.info("Milvus stats: %s total=%d", stats, sum(stats.values()))

    from agents.orchestrate import orchestrate_query

    results = []
    for i, case in enumerate(cases, 1):
        logger.info("=" * 60)
        logger.info("[%d/%d] %s: %s", i, len(cases), case.case_id, case.question[:60])

        t0 = time.perf_counter()
        try:
            resp = orchestrate_query(
                user_query=case.question,
                user_id="default",
                collection=col,
                top_k=5,
                search_cold=True,
                use_rerank=True,
                use_llm_synthesis=True,
                skip_qa_cache=True,
            )
            route = resp.route_info or {}
            actual_intent = route.get("intent", "?")
            actual_strategy = route.get("strategy", "?")
            answer_preview = resp.answer[:100]
            source_count = len(resp.sources)
        except Exception as e:
            logger.warning("orchestrate_query failed for %s: %s", case.case_id, e)
            actual_intent = "error"
            actual_strategy = "error"
            answer_preview = f"ERROR: {e}"
            source_count = 0

        elapsed = (time.perf_counter() - t0) * 1000

        intent_ok = actual_intent == case.expected_intent
        strategy_ok = actual_strategy == case.expected_strategy
        passed = intent_ok and strategy_ok

        results.append({
            "case": case,
            "actual_intent": actual_intent,
            "actual_strategy": actual_strategy,
            "passed": passed,
            "intent_ok": intent_ok,
            "strategy_ok": strategy_ok,
            "elapsed_ms": elapsed,
            "answer_preview": answer_preview,
            "source_count": source_count,
        })

    _print_results(results, mode="full-pipeline")
    _save_report(results)


def _print_results(results, mode="full-pipeline"):
    """打印结果表格。"""
    print(f"\n{'=' * 90}")
    print(f"  意图路由测试结果 (mode={mode}, {len(results)} cases)")
    print(f"{'=' * 90}")

    pass_count = 0
    fail_count = 0

    for r in results:
        case = r["case"]
        status = "PASS" if r["passed"] else "FAIL"
        if r["passed"]:
            pass_count += 1
        else:
            fail_count += 1

        intent_mark = "v" if r["intent_ok"] else "X"
        strategy_mark = "v" if r["strategy_ok"] else "X"

        line = (
            f"  {status:4s} [{case.case_id:12s}] "
            f"expect={case.expected_intent}/{case.expected_strategy:10s} "
            f"actual={r['actual_intent']}/{r['actual_strategy']:10s} "
            f"[{intent_mark}/{strategy_mark}] "
            f"{r['elapsed_ms']:6.0f}ms "
            f"| {case.question[:45]}"
        )
        print(line)

    total = len(results)
    rate = pass_count / total * 100 if total else 0
    print(f"{'─' * 90}")
    print(f"  总计: {total}  通过: {pass_count}  失败: {fail_count}  通过率: {rate:.0f}%")
    print(f"{'=' * 90}")

    if fail_count > 0:
        print(f"\n  失败用例详情:")
        for r in results:
            if not r["passed"]:
                case = r["case"]
                print(f"    [{case.case_id}] {case.question}")
                print(f"      期望: {case.expected_intent}/{case.expected_strategy}")
                print(f"      实际: {r['actual_intent']}/{r['actual_strategy']}")
                print(f"      说明: {case.note}")
                print()


def _save_report(results):
    """保存 JSON 报告。"""
    out_dir = str(Path(__file__).parent / "reports")
    os.makedirs(out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, f"intent_test_{ts}.json")

    report = {
        "timestamp": ts,
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "failed": sum(1 for r in results if not r["passed"]),
        "details": [
            {
                "case_id": r["case"].case_id,
                "question": r["case"].question,
                "expected_intent": r["case"].expected_intent,
                "expected_strategy": r["case"].expected_strategy,
                "actual_intent": r["actual_intent"],
                "actual_strategy": r["actual_strategy"],
                "passed": r["passed"],
                "elapsed_ms": round(r["elapsed_ms"], 0),
                "answer_preview": r.get("answer_preview", ""),
                "source_count": r.get("source_count", 0),
                "note": r["case"].note,
            }
            for r in results
        ],
    }

    with open(path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)
    print(f"\nJSON 报告: {path}")


if __name__ == "__main__":
    main()
