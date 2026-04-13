"""
轻量因果图：纯 Python，无第三方依赖。
支持 BFS 多跳路径查找与 do-calculus 风格干预分析。
"""
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

from causal.extractor import CausalTriple


class CausalGraph:
    def __init__(self):
        # {cause_node: [(effect, relation, confidence, chunk_id), ...]}
        self._fwd: Dict[str, list] = defaultdict(list)
        self._bwd: Dict[str, list] = defaultdict(list)

    def build(self, triples: List[CausalTriple]) -> "CausalGraph":
        for t in triples:
            self._fwd[t.cause].append(
                (t.effect, t.relation, t.confidence, t.source_chunk_id)
            )
            self._bwd[t.effect].append(
                (t.cause, t.relation, t.confidence, t.source_chunk_id)
            )
        return self

    @property
    def nodes(self) -> set:
        return set(self._fwd) | set(self._bwd)

    def find_paths(
        self,
        source: str,
        target: Optional[str] = None,
        max_hops: int = 3,
        max_paths: int = 8,
    ) -> List[List[dict]]:
        """
        BFS 多跳路径查找。
        每步记录 {from, relation, to, confidence}。
        """
        results: List[List[dict]] = []
        # (当前节点, 已访问节点集, 已走路径)
        queue: deque = deque([(source, {source}, [])])

        while queue and len(results) < max_paths:
            node, visited, path = queue.popleft()

            if path:  # 至少走了一步才记录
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

    def counterfactual(self, intervention_node: str) -> Dict[str, str]:
        """
        do-calculus 风格干预分析：
        切断 intervention_node 的所有输入边后，BFS 传播下游影响。
        返回 {受影响节点: 首条关系类型}
        """
        affected: Dict[str, str] = {}
        queue: deque = deque([intervention_node])
        while queue:
            n = queue.popleft()
            for (effect, rel, _, _) in self._fwd.get(n, []):
                if effect not in affected:
                    affected[effect] = rel
                    queue.append(effect)
        return affected

    def match_entities(self, query: str) -> Tuple[Optional[str], Optional[str]]:
        """
        在 query 中匹配已知图节点，返回 (source_node, target_node)。
        按长度降序匹配，优先长实体，避免短名称提前命中。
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
