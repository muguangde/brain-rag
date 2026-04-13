"""
结构因果方程与后门调整公式（Pearl SCM 核心计算模块）。

结构方程（Pearl 2009, Chapter 1）：
  V_i = f_i(PA_i, U_i) = sigmoid( Σ_j α_ij · V_j  +  U_i )
  · α_ij：有符号因果系数（正 = 促进/激活，负 = 抑制/预防）
  · U_i ~ N(0, σ²_i)：外生变量，代表所有未观测的背景因素
  · σ_i = sqrt( max(0, 1 - Σ|α_ij|) )：父节点无法解释的残差方差

后门调整公式（Pearl 2009, Theorem 3.3.2）：
  P(Y=1 | do(X=1)) = Σ_z  P(Y=1 | X=1, Z=z) · P(Z=z)
  在满足后门准则的调整集 Z 下，可消除混淆偏差，得到无偏因果效应估计。

反事实双网络法（Pearl 2009, Chapter 7）：
  Y_x(u) = f_Y( PA_Y |_{do(X=x)}, U_Y=u )
  Step 1 Abduction：在事实世界传播，推断外生变量 U 的实现值
  Step 2 Action：施加干预 do(X=x)
  Step 3 Prediction：用 Step 1 的 U 值在干预网络传播，得到 Y 的反事实值
"""
import math
import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# 关系类型 → 系数符号映射
POSITIVE_RELATIONS: Set[str] = {"激活", "促进", "上调", "导致", "结合", "相关"}
NEGATIVE_RELATIONS: Set[str] = {"抑制", "下调", "预防"}


def _sigmoid(x: float) -> float:
    """数值稳定的 sigmoid：将实数映射到 (0, 1)，代表激活水平。"""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def signed_coef(relation: str, confidence: float) -> float:
    """
    根据关系类型返回有符号因果系数 α_ij。
    抑制性关系（抑制/下调/预防）取负值，代表负向因果效应。
    """
    if relation in NEGATIVE_RELATIONS:
        return -abs(confidence)
    return abs(confidence)


# ── 结构方程 ──────────────────────────────────────────────────────────────────

@dataclass
class StructuralEquation:
    """
    Pearl SCM 中单个内生变量 V_i 的结构方程。

    V_i = sigmoid( Σ_j α_ij · PA_j  +  U_i )

    属性：
      variable:      内生变量名称
      parents:       {父节点名: 有符号系数 α_ij}
      exogenous_std: σ_i，外生变量 U_i 的标准差
                     σ_i = sqrt(max(0, 1 - Σ|α_ij|))
                     父节点解释力越强，σ_i 越小，外生不确定性越低
    """
    variable: str
    parents: Dict[str, float]   # {parent_var: signed_coefficient α_ij}
    exogenous_std: float         # σ_i = std(U_i)

    def evaluate(
        self,
        parent_vals: Dict[str, float],
        u: float = 0.0,
    ) -> float:
        """
        计算 V_i 的激活水平（∈ (0,1)）。
        u：外生变量的实现值，默认取期望值 0（均值）。
        """
        linear = (
            sum(coef * parent_vals.get(p, 0.5) for p, coef in self.parents.items())
            + u
        )
        return _sigmoid(linear)


# ── 完整 SCM 模型 ─────────────────────────────────────────────────────────────

class SCMModel:
    """
    完整的结构因果模型（Pearl SCM）。

    包含：
      equations: {var: StructuralEquation}  — 所有内生变量的结构方程
      fwd / bwd: 有向图邻接表               — 用于 d-分离和路径查找
    支持：
      propagate()         — 通过结构方程传播激活值
      backdoor_adjustment()  — 后门调整公式计算 P(Y|do(X))
      counterfactual_effect() — 双网络法反事实计算
    """

    def __init__(
        self,
        equations: Dict[str, StructuralEquation],
        fwd: Dict[str, list],
        bwd: Dict[str, list],
    ):
        self.equations = equations
        self.fwd = fwd
        self.bwd = bwd

    @classmethod
    def build(cls, triples) -> "SCMModel":
        """
        从因果三元组列表构建 SCM。

        每条三元组 (cause, relation, effect, confidence) 对应：
          effect 的结构方程中新增父节点项：α = signed_coef(relation, confidence)
        外生变量 σ_i 由父节点已解释方差决定。
        """
        parent_map: Dict[str, Dict[str, float]] = defaultdict(dict)
        fwd: Dict[str, list] = defaultdict(list)
        bwd: Dict[str, list] = defaultdict(list)

        for t in triples:
            coef = signed_coef(t.relation, t.confidence)
            parent_map[t.effect][t.cause] = coef
            fwd[t.cause].append((t.effect, t.relation, t.confidence, t.source_chunk_id))
            bwd[t.effect].append((t.cause, t.relation, t.confidence, t.source_chunk_id))

        equations: Dict[str, StructuralEquation] = {}
        all_nodes = set(fwd.keys()) | set(bwd.keys())

        for node in all_nodes:
            parents = parent_map.get(node, {})
            # σ_i = sqrt(max(0, 1 - Σ|α_ij|))
            explained = min(sum(abs(v) for v in parents.values()), 1.0)
            exo_std = math.sqrt(max(0.0, 1.0 - explained))
            equations[node] = StructuralEquation(
                variable=node,
                parents=parents,
                exogenous_std=exo_std,
            )

        return cls(equations, dict(fwd), dict(bwd))

    # ── 传播 ──────────────────────────────────────────────────────────────────

    def propagate(
        self,
        seed_values: Optional[Dict[str, float]] = None,
        interventions: Optional[Dict[str, float]] = None,
        max_iter: int = 20,
        tol: float = 1e-4,
    ) -> Dict[str, float]:
        """
        通过结构方程迭代传播激活值，直至收敛。

        seed_values:   初始激活值（代表外生变量 U_i 的实现）
        interventions: do(X=x) 干预集合，干预节点切断父节点连接，固定为指定值
        max_iter:      最大迭代次数（处理图中可能存在的环）
        tol:           收敛判断阈值（激活值变化量）
        """
        interventions = interventions or {}
        all_nodes = set(self.equations.keys())

        # 初始化：干预节点固定，其余取 seed 或默认 0.5（最大不确定性）
        values: Dict[str, float] = {}
        for node in all_nodes:
            if node in interventions:
                values[node] = float(interventions[node])
            elif seed_values and node in seed_values:
                values[node] = float(seed_values[node])
            else:
                values[node] = 0.5

        # 迭代传播（处理有环情况下的不动点求解）
        for _ in range(max_iter):
            new_values = dict(values)
            for node, eq in self.equations.items():
                if node in interventions:
                    new_values[node] = float(interventions[node])
                    continue
                new_values[node] = eq.evaluate(values)

            delta = max(abs(new_values[n] - values[n]) for n in all_nodes)
            values = new_values
            if delta < tol:
                break

        return values

    # ── 后门调整公式 ──────────────────────────────────────────────────────────

    def backdoor_adjustment(
        self,
        X: str,
        Y: str,
        Z: Set[str],
    ) -> float:
        """
        后门调整公式（Pearl 2009, Theorem 3.3.2）：

          P(Y=1 | do(X=1)) = Σ_z  P(Y=1 | X=1, Z=z) · P(Z=z)

        实现：对 Z 中每个节点枚举 {0, 1} 两种取值，共 2^|Z| 种组合，
        加权求和（假设 Z 节点服从均匀先验 P(Z=z) = 1/2^|Z|）。

        当 |Z| > 4 时，改用 4 个均匀采样点近似（避免指数爆炸）。
        """
        if not Z:
            # 无需调整（无混淆变量）：直接计算 do(X=1) 的传播效果
            vals = self.propagate(interventions={X: 1.0})
            return round(vals.get(Y, 0.5), 4)

        z_nodes = list(Z)
        n_z = len(z_nodes)

        # 枚举策略：|Z| <= 4 精确枚举，|Z| > 4 采用等间距采样
        if n_z <= 4:
            n_combinations = 2 ** n_z
            combinations = [
                {z_nodes[i]: float((mask >> i) & 1) for i in range(n_z)}
                for mask in range(n_combinations)
            ]
            weight = 1.0 / n_combinations
        else:
            # 采样 16 个均匀点替代全枚举
            import random
            random.seed(42)
            sample_size = 16
            combinations = [
                {z: random.uniform(0.2, 0.8) for z in z_nodes}
                for _ in range(sample_size)
            ]
            weight = 1.0 / sample_size

        total_effect = 0.0
        for z_vals in combinations:
            interv = {X: 1.0, **z_vals}          # do(X=1) 且固定 Z=z
            vals = self.propagate(interventions=interv)
            total_effect += vals.get(Y, 0.5) * weight

        logger.info(
            "backdoor_adjustment X=%s Y=%s Z=%s effect=%.4f",
            X, Y, Z, total_effect,
        )
        return round(total_effect, 4)

    # ── 反事实双网络法 ────────────────────────────────────────────────────────

    def counterfactual_effect(
        self,
        X: str,
        Y: str,
        x_factual: float = 1.0,
        x_counter: float = 0.0,
    ) -> Tuple[float, float, float]:
        """
        双网络法（Twin Network，Pearl 2009, Chapter 7）。

        问：在事实世界 X=x_factual 已发生的情况下，
            若 X 反事实地取 x_counter，Y 会如何？

        三步骤：
          Step 1 Abduction：在事实世界传播，用结果值近似推断 U_i 的实现
          Step 2 Action：在反事实网络施加 do(X=x_counter)
          Step 3 Prediction：用 Step 1 的 U 实现在反事实网络传播，得到 Y 的反事实值

        返回：(y_factual, y_counterfactual, individual_treatment_effect)
        ITE = y_factual - y_counterfactual
        """
        # Step 1: Abduction — 事实世界传播，推断外生变量 U 的实现
        factual_vals = self.propagate(interventions={X: x_factual})
        y_factual = factual_vals.get(Y, 0.5)

        # Step 2+3: Action + Prediction
        # 用 factual_vals 作为 seed（保留 U 的实现），再施加反事实干预
        counter_vals = self.propagate(
            seed_values=factual_vals,
            interventions={X: x_counter},
        )
        y_counter = counter_vals.get(Y, 0.5)

        ite = round(y_factual - y_counter, 4)
        logger.info(
            "counterfactual X=%s Y=%s x_fact=%.2f x_count=%.2f "
            "y_fact=%.4f y_count=%.4f ITE=%.4f",
            X, Y, x_factual, x_counter, y_factual, y_counter, ite,
        )
        return round(y_factual, 4), round(y_counter, 4), ite
