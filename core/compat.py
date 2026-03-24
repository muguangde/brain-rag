"""
兼容性补丁：解决 FlagEmbedding 与新版 transformers 的导入冲突。
transformers 4.52+ 移除了 is_torch_fx_available，需在导入 FlagEmbedding 前注入。

Milvus 2.4：部分版本将相似度填入 distances 而非 scores，pymilvus 仅读 scores 导致恒为 0。
本补丁在 scores 全 0 时回退到 distances。
"""
import logging
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


def _parse_search_result_data_patched(
    self: Any,
    res: Any,
    round_decimal: Optional[int],
) -> List[List[Dict[str, Any]]]:
    """scores 全 0 时使用 distances（Milvus 2.4 兼容）"""
    _pk_name = res.primary_field_name or "id"
    all_pks: List[Union[str, int]] = []
    if res.ids.HasField("int_id"):
        all_pks = list(res.ids.int_id.data)
    elif res.ids.HasField("str_id"):
        all_pks = list(res.ids.str_id.data)

    scores_list = list(res.scores)
    distances_list = list(res.distances) if res.distances else []
    need_count = sum(res.topks) if res.topks else 0
    if scores_list and any(abs(s) > 1e-9 for s in scores_list):
        raw = scores_list
    elif distances_list and len(distances_list) >= need_count:
        raw = distances_list
    else:
        raw = scores_list

    if isinstance(round_decimal, int) and round_decimal > 0:
        all_scores = [round(x, round_decimal) for x in raw]
    else:
        all_scores = raw

    data = []
    nq_thres = 0
    for topk in res.topks:
        start, end = nq_thres, nq_thres + topk
        from pymilvus.client.search_result import HybridHits
        data.append(
            HybridHits(
                start, end, all_pks, all_scores,
                res.fields_data, res.output_fields, res.highlight_results, _pk_name,
            )
        )
        nq_thres += topk
    return data


def patch_milvus_search_scores() -> None:
    """Milvus hits score/distance 恒为 0 时，尝试从 distances 读取"""
    try:
        from pymilvus.client import search_result
        search_result.SearchResult._parse_search_result_data = _parse_search_result_data_patched
        logger.info("Patched pymilvus: use distances fallback when scores all zero")
    except Exception as e:
        logger.warning("Could not patch pymilvus: %s", e)


def patch_transformers_for_flagembedding() -> None:
    """在导入 FlagEmbedding 前调用，修复 is_torch_fx_available 缺失"""
    try:
        import transformers.utils.import_utils as iu
        if not hasattr(iu, "is_torch_fx_available"):
            iu.is_torch_fx_available = lambda: iu.is_torch_available()
            logger.debug("Patched transformers: is_torch_fx_available")
    except Exception as e:
        logger.warning("Could not patch transformers: %s", e)
