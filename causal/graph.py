"""
因果图（CausalGraph）— 整合 SCM 结构方程与 BFS 路径推理。

对外提供：
  build(triples)        — 构建图结构 + SCM 模型
  find_paths()          — BFS 多跳路径查找
  d_separated()         — Bayes Ball d-分离检验
  find_adjustment_set() — 后门准则调整集搜索
  scm                   — 完整 SCMModel（结构方程 + 后门调整 + 反事实）
"""
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

from causal.extractor import CausalTriple
from causal.adjustment import SCMModel
from causal.dsep import d_separated as _d_separated, find_backdoor_set


class CausalGraph:

    def __init__(self):
        # 邻接表：正向 {cause: [(effect, relation, conf, chunk_id), ...]}
        self._fwd: Dict[str, list] = defaultdict(list)
        # 邻接表：反向 {effect: [(cause, relation, conf, chunk_id), ...]}
        self._bwd: Dict[str, list] = defaultdict(list)
        # 关联的完整 SCM 模型（build 后可用）
        self.scm: Optional[SCMModel] = None

    def build(self, triples: List[CausalTriple]) -> "CausalGraph":
        """从三元组构建图结构，同时构建 SCM（结构方程 + 外生变量）。"""
        for t in triples:
            self._fwd[t.cause].append(
                (t.effect, t.relation, t.confidence, t.source_chunk_id)
            )
            self._bwd[t.effect].append(
                (t.cause, t.relation, t.confidence, t.source_chunk_id)
            )
        self.scm = SCMModel.build(triples)
        return self

    @property
    def nodes(self) -> Set[str]:
        return set(self._fwd) | set(self._bwd)

    # ── BFS 路径查找 ──────────────────────────────────────────────────────────

    def find_paths(
        self,
        source: str,
        target: Optional[str] = None,
        max_hops: int = 3,
        max_paths: int = 8,
    ) -> List[List[dict]]:
        """
        BFS 多跳路径查找（无环，深度受控）。
        每步记录 {from, relation, to, confidence}。
        注意：这里找到的是图结构路径（潜在因果路径），
        活跃性需通过 d_separated() 进一步验证。
        """
        results: List[List[dict]] = []
        queue: deque = deque([(source, {source}, [])])

        while queue and len(results) < max_paths:
            node, visited, path = queue.popleft()

            if path:
                if target is None or node == target:
                    results.append(path)
                if target and node == target:
                    continue

            if len(path) >= max_hops:
                continue

            for (effect, rel, conf, _) in self._fwd.get(node, []):
                if effect not in visited:
                    queue.append((
                        effect,
                        visited | {effect},
                        path + [{
                            "from": node,
                            "relation": rel,
                            "to": effect,
                            "confidence": conf,
                        }],
                    ))

        return results

    # ── Pearl SCM 工具方法 ────────────────────────────────────────────────────

    def d_separated(self, X: str, Y: str, Z: Set[str]) -> bool:
        """
        调用 Bayes Ball 算法检验 X ⊥ Y | Z。
        返回 True = d-分离（条件独立）；False = 存在活跃因果路径。
        """
        return _d_separated(dict(self._fwd), dict(self._bwd), X, Y, Z)

    def find_adjustment_set(self, X: str, Y: str) -> Optional[Set[str]]:
        """
        寻找满足后门准则的调整集 Z。
        返回 None 表示因果效应不可识别（存在不可测混淆）。
        """
        return find_backdoor_set(dict(self._fwd), dict(self._bwd), X, Y)

    def match_entities(self, query: str) -> Tuple[Optional[str], Optional[str]]:
        """
        从查询文本中匹配图节点，返回 (source_node, target_node)。
        按长度降序优先匹配，避免短名称提前命中长实体（如"EGF"先于"EGFR"）。
        """
        source, target = None, None
        for node in sorted(self.nodes, key=len, reverse=True):
            if node in query:
                if source is None:
                    source = node
                elif node != source:
                    target = node
                    break
        return source, target
