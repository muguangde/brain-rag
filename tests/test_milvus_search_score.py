"""
Milvus 搜索 score 验证脚本。
直接运行: python tests/test_milvus_search_score.py
搜索「差旅报销标准」并打印返回的 score/distance。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 环境/兼容性
try:
    from core.hf_env import setup_hf_env
    setup_hf_env()
except Exception:
    pass


def main():
    print("=" * 60)
    print("Milvus 搜索 score 测试: query='差旅报销标准'")
    print("=" * 60)

    from store.milvus_store import MilvusCollection
    from etl.embedder import encode_dense

    col = MilvusCollection()
    query = "差旅报销标准"
    vecs = encode_dense([query])
    query_vec = vecs[0]
    vec_norm = sum(x * x for x in query_vec) ** 0.5
    print(f"\nquery='{query}' | vec_norm={vec_norm:.6f}")
    if vec_norm < 1e-6:
        print("⚠ vec_norm≈0: FlagEmbedding 未加载，query 向量全 0，IP 分数必为 0")
        print("  (API 运行时通常已加载，本脚本单独跑可能未加载)")

    # 1. 无 patch
    print("\n--- 无 patch（原始 pymilvus 解析）---")

    res = col._col.search(
        data=[query_vec],
        anns_field="dense_vector",
        param={"metric_type": "IP", "params": {"ef": 128}},
        limit=10,
        partition_names=["hot", "warm"],
    )
    for i, hits in enumerate(res):
        print(f"\n[nq={i}] hits={len(hits)}")
        for j, h in enumerate(hits[:5]):
            cid = str(h.id)[:20] + "..." if len(str(h.id)) > 20 else h.id
            print(f"  [{j}] id={cid} score={h.score} distance={h.distance}")
        if len(hits) > 5:
            print(f"  ... 共 {len(hits)} 条")

    # 1.5 打印原始 gRPC 响应中的 scores/distances（诊断用）
    print("\n--- 原始 gRPC 响应 (scores/distances) ---")
    _orig_parse = None
    def _debug_parse(self, res, round_decimal):
        scores = list(res.scores) if res.scores else []
        dists = list(res.distances) if res.distances else []
        print(f"  res.scores   len={len(scores)} sample={scores[:5]}")
        print(f"  res.distances len={len(dists)} sample={dists[:5]}")
        return _orig_parse(self, res, round_decimal)
    from pymilvus.client import search_result
    _orig_parse = search_result.SearchResult._parse_search_result_data
    search_result.SearchResult._parse_search_result_data = _debug_parse
    col._col.search(data=[query_vec], anns_field="dense_vector",
        param={"metric_type": "IP", "params": {"ef": 128}},
        limit=10, partition_names=["hot", "warm"])
    search_result.SearchResult._parse_search_result_data = _orig_parse

    print("\n--- 结论 ---")
    print("当前项目不再依赖 compat patch，请以原始 pymilvus 返回值为准。")


if __name__ == "__main__":
    main()
