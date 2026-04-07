"""
RAG 评估入口脚本。

走完整 orchestrate_query 链路（线上 Milvus + bge-m3 + bge-reranker + qwen-plus），
用 ragas 框架的 faithfulness / context_precision / context_recall 三项指标评估。

┌─────────────────────────────────────────────────────────────────┐
│                         评估流程                                │
│                                                                 │
│  1. 连接线上 Milvus                                             │
│  2. 加载 dataset.py 中的测试用例 (EvalCase)                     │
│  3. 逐题调用 orchestrate_query 完整链路：                       │
│     Intent → Guard → Cascade(bge-m3) → Rerank → Dedup → LLM    │
│  4. 从 QueryResponse 中提取 answer + contexts (parent_content)  │
│  5. 连同 ground_truth 一起送入 ragas.evaluate()                 │
│  6. 输出评估报告 + 保存 JSON                                    │
└─────────────────────────────────────────────────────────────────┘

使用方式：

  # 默认跑全部 28 题
  cd /opt/project/brain-rag
  .venv/bin/python tests/rag_eval/run_eval.py

  # 只跑员工手册前 5 题（快速验证）
  .venv/bin/python tests/rag_eval/run_eval.py --cases handbook --limit 5

  # 只跑专利文档
  .venv/bin/python tests/rag_eval/run_eval.py --cases patent

  # 只跑 AIQF 论文，top_k=3
  .venv/bin/python tests/rag_eval/run_eval.py --cases aiqf --top-k 3

  # 不走 LLM 合成答案（直接拼接检索内容做 answer）
  .venv/bin/python tests/rag_eval/run_eval.py --no-llm-synthesis
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ["RAGAS_DO_NOT_TRACK"] = "true"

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
logger = logging.getLogger("rag_eval")


def parse_args():
    parser = argparse.ArgumentParser(description="RAG 评估 (ragas)")
    parser.add_argument(
        "--cases", default="all",
        choices=["all", "handbook", "patent", "aiqf",
                 "med", "rag-med", "clin-agent", "prompt-pill",
                 "ai-06", "ai-pv", "ich-gcp", "nmpa-gcp", "gcp-faq", "pv",
                 "med3"],
        help="评估哪组测试用例 (default: all)",
    )
    parser.add_argument("--limit", type=int, default=0, help="只取前 N 题 (0=全部)")
    parser.add_argument("--top-k", type=int, default=5, help="检索 top_k (default: 5)")
    parser.add_argument("--no-llm-synthesis", action="store_true", help="不走 LLM 合成答案")
    parser.add_argument("--exclude-compound", action="store_true",
                        help="排除 needs_decomposition=True 的复合问题")
    return parser.parse_args()


def load_cases(group: str, limit: int, exclude_compound: bool = False):
    from dataset import HANDBOOK_CASES, PATENT_CASES, AIQF_CASES, ALL_CASES
    from dataset2 import ALL_MED_CASES, get_cases_by_prefix
    from dataset3 import ALL_MED_CASES_V3

    mapping = {
        "all": ALL_CASES,
        "handbook": HANDBOOK_CASES,
        "patent": PATENT_CASES,
        "aiqf": AIQF_CASES,
        "med": ALL_MED_CASES,
        "rag-med":     get_cases_by_prefix("RAG-MED"),
        "clin-agent":  get_cases_by_prefix("CLIN-AGENT"),
        "prompt-pill": get_cases_by_prefix("PROMPT-PILL"),
        "ai-06":       get_cases_by_prefix("AI-06"),
        "ai-pv":       get_cases_by_prefix("AI-PV"),
        "ich-gcp":     get_cases_by_prefix("ICH-GCP"),
        "nmpa-gcp":    get_cases_by_prefix("NMPA-GCP"),
        "gcp-faq":     get_cases_by_prefix("GCP-FAQ"),
        "pv":          get_cases_by_prefix("PV-"),
        "med3": ALL_MED_CASES_V3,
    }
    cases = mapping[group]
    if exclude_compound:
        cases = [c for c in cases if not getattr(c, "needs_decomposition", False)]
    if limit > 0:
        cases = cases[:limit]
    return cases


def main():
    args = parse_args()

    # 1. 加载环境变量 & 连接 Milvus
    from dotenv import load_dotenv
    load_dotenv(Path(_ROOT) / ".env")

    logger.info("连接线上 Milvus...")
    from store.milvus_store import MilvusCollection
    col = MilvusCollection()
    stats = col.stats()
    logger.info("Milvus stats: %s  total=%d", stats, sum(stats.values()))

    # 2. 加载测试用例
    cases = load_cases(args.cases, args.limit, exclude_compound=args.exclude_compound)
    use_llm = not args.no_llm_synthesis
    logger.info("评估配置: cases=%s(%d题) top_k=%d llm_synthesis=%s", args.cases, len(cases), args.top_k, use_llm)
    for c in cases:
        logger.info("  [%s] %s", c.case_id, c.question)

    # 3. 收集 RAG 样本
    from evaluator import collect_rag_samples
    logger.info("=" * 60)
    logger.info("调用 orchestrate_query 完整链路收集样本...")
    logger.info("=" * 60)

    samples = collect_rag_samples(
        cases=cases,
        collection=col,
        top_k=args.top_k,
        search_cold=True,
        use_llm_synthesis=use_llm,
    )

    for i, case in enumerate(cases):
        print(f"\n{'─' * 60}")
        print(f"[{case.case_id}] {case.question}")
        print(f"  ground_truth: {samples['ground_truth'][i]}")
        print(f"  answer (前300字): {samples['answer'][i][:300]}")
        print(f"  contexts 数量: {len(samples['contexts'][i])}")
        for j, ctx in enumerate(samples['contexts'][i]):
            print(f"    ctx[{j}] (前120字): {ctx[:120]}...")

    # 4. ragas 评估
    logger.info("=" * 60)
    logger.info("调用 ragas.evaluate() ...")
    logger.info("=" * 60)

    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import faithfulness, context_precision, context_recall
    from core.llm_config import load_llm_config
    from langchain_openai import ChatOpenAI

    llm_cfg = load_llm_config()
    eval_model = os.environ.get("RAGAS_EVAL_MODEL") or "qwen-max"
    eval_base_url = os.environ.get("RAGAS_EVAL_BASE_URL") or llm_cfg.base_url
    eval_api_key = os.environ.get("RAGAS_EVAL_API_KEY") or llm_cfg.api_key
    eval_llm = ChatOpenAI(
        model=eval_model,
        openai_api_key=eval_api_key,
        openai_api_base=eval_base_url,
        temperature=0.0,
    )
    logger.info("评估 LLM: %s (独立于 RAG 合成所用的 %s)", eval_model, llm_cfg.model)

    metric_list = [faithfulness, context_precision, context_recall]
    metric_names = ["faithfulness", "context_precision", "context_recall"]

    score = evaluate(Dataset.from_dict(samples), metrics=metric_list, llm=eval_llm)

    # 5. 输出结果
    df = score.to_pandas()
    available = [m for m in metric_names if m in df.columns]

    print(f"\n{'=' * 70}")
    print(f"  RAGAS 评估结果  ({args.cases}, {len(cases)} 题)")
    print(f"{'=' * 70}")
    print(f"\n  整体均值:")
    for m in available:
        print(f"    {m:25s}: {df[m].mean():.4f}")

    print(f"\n  逐题明细:")
    for i, (_, row) in enumerate(df.iterrows()):
        vals = "  ".join(f"{m}={row.get(m, float('nan')):.2f}" for m in available)
        print(f"    [{cases[i].case_id}] {vals}  | {cases[i].question[:45]}")
    print(f"{'=' * 70}")

    # 6. 保存报告
    out_dir = str(Path(__file__).parent / "reports")
    os.makedirs(out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    json_path = os.path.join(out_dir, f"eval_{args.cases}_{ts}.json")
    report = {
        "config": {
            "cases": args.cases,
            "limit": args.limit,
            "top_k": args.top_k,
            "llm_synthesis": use_llm,
            "llm_model": llm_cfg.model,
            "rag_model": llm_cfg.model,
            "eval_model": eval_model,
            "collection": col._name,
        },
        "summary": {m: round(float(df[m].mean()), 4) for m in available},
        "details": df.to_dict(orient="records"),
    }
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2, default=str)
    print(f"\nJSON 报告: {json_path}")

    # 7. 生成 HTML 表格报告
    html_path = os.path.join(out_dir, f"eval_{args.cases}_{ts}.html")
    _generate_html_report(cases, samples, df, available, report["summary"], report["config"], html_path)
    print(f"HTML 报告: {html_path}")


def _generate_html_report(cases, samples, df, metrics, summary, config, html_path):
    """生成一份直观的 HTML 表格报告。"""

    def _score_color(v):
        if v != v:
            return "#999"
        if v >= 0.9:
            return "#16a34a"
        if v >= 0.7:
            return "#ca8a04"
        return "#dc2626"

    def _score_bg(v):
        if v != v:
            return "#f3f4f6"
        if v >= 0.9:
            return "#dcfce7"
        if v >= 0.7:
            return "#fef9c3"
        return "#fee2e2"

    summary_rows = ""
    for m in metrics:
        v = summary.get(m, float("nan"))
        summary_rows += f'<tr><td style="padding:8px 16px;font-weight:500">{m}</td>'
        summary_rows += f'<td style="padding:8px 16px;text-align:center;background:{_score_bg(v)};color:{_score_color(v)};font-weight:700;font-size:18px">{v:.4f}</td></tr>\n'

    detail_rows = ""
    for i, (_, row) in enumerate(df.iterrows()):
        case = cases[i]
        answer_preview = samples["answer"][i][:150].replace("<", "&lt;").replace(">", "&gt;")
        ctx_count = len(samples["contexts"][i])
        gt = (
            samples["ground_truth"][i]
            .replace("；", " / ")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

        cells = f'<td style="padding:6px 10px;white-space:nowrap">{case.case_id}</td>'
        cells += f'<td style="padding:6px 10px">{case.question}</td>'
        for m in metrics:
            v = row.get(m, float("nan"))
            cells += f'<td style="padding:6px 10px;text-align:center;background:{_score_bg(v)};color:{_score_color(v)};font-weight:600">{v:.2f}</td>'
        cells += f'<td style="padding:6px 10px;text-align:center">{ctx_count}</td>'
        cells += f'<td style="padding:6px 10px;font-size:12px;color:#666;max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="{gt}">{gt}</td>'
        cells += f'<td style="padding:6px 10px;font-size:12px;color:#444;max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="{answer_preview}">{answer_preview}</td>'
        bg = "#fff" if i % 2 == 0 else "#f9fafb"
        detail_rows += f'<tr style="background:{bg}">{cells}</tr>\n'

    metric_headers = "".join(f'<th style="padding:8px 10px;text-align:center">{m}</th>' for m in metrics)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>RAG 评估报告</title>
<style>
  body {{ font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; margin: 0; padding: 24px; background: #f5f5f5; color: #333; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin-bottom: 4px; }}
  .subtitle {{ color: #888; font-size: 13px; margin-bottom: 24px; }}
  .card {{ background: #fff; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,.08); padding: 20px; margin-bottom: 20px; }}
  .card h2 {{ font-size: 16px; margin: 0 0 12px; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th {{ background: #f1f5f9; padding: 8px 10px; text-align: left; font-size: 13px; color: #555; position: sticky; top: 0; }}
  td {{ border-bottom: 1px solid #f0f0f0; font-size: 13px; }}
  .config-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 8px; }}
  .config-item {{ font-size: 13px; }} .config-item span {{ color: #888; }}
</style>
</head>
<body>
<div class="container">
  <h1>RAG 评估报告</h1>
  <p class="subtitle">生成时间: {time.strftime("%Y-%m-%d %H:%M:%S")} &nbsp;|&nbsp; collection: {config.get("collection","")} &nbsp;|&nbsp; RAG生成模型: {config.get("rag_model", config.get("llm_model",""))} &nbsp;|&nbsp; 评判模型: {config.get("eval_model","")}</p>

  <div class="card">
    <h2>评估配置</h2>
    <div class="config-grid">
      <div class="config-item"><span>用例组: </span>{config.get("cases","")}</div>
      <div class="config-item"><span>题数: </span>{len(cases)}</div>
      <div class="config-item"><span>top_k: </span>{config.get("top_k","")}</div>
      <div class="config-item"><span>LLM合成: </span>{"是" if config.get("llm_synthesis") else "否"}</div>
      <div class="config-item"><span>RAG生成模型: </span>{config.get("rag_model", config.get("llm_model",""))}</div>
      <div class="config-item"><span>评判模型: </span>{config.get("eval_model","")}</div>
    </div>
  </div>

  <div class="card">
    <h2>整体指标</h2>
    <table>{summary_rows}</table>
  </div>

  <div class="card">
    <h2>逐题明细</h2>
    <div style="overflow-x:auto">
    <table>
      <thead><tr>
        <th style="padding:8px 10px">ID</th>
        <th style="padding:8px 10px">问题</th>
        {metric_headers}
        <th style="padding:8px 10px;text-align:center">上下文数</th>
        <th style="padding:8px 10px">期望答案</th>
        <th style="padding:8px 10px">回答摘要</th>
      </tr></thead>
      <tbody>{detail_rows}</tbody>
    </table>
    </div>
  </div>

  <div class="card" style="font-size:12px;color:#aaa;text-align:center">
    评分标准: <span style="color:#16a34a">■</span> ≥0.9 优秀 &nbsp;
    <span style="color:#ca8a04">■</span> ≥0.7 合格 &nbsp;
    <span style="color:#dc2626">■</span> &lt;0.7 待改进
  </div>
</div>
</body>
</html>"""

    with open(html_path, "w", encoding="utf-8") as fp:
        fp.write(html)


if __name__ == "__main__":
    main()
