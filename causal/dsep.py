"""
d-分离检验（d-Separation）—— Bayes Ball 算法（Shachter 1998）。

Pearl SCM 的核心读取工具：判断 DAG 中两个变量在给定条件集 Z 下是否条件独立。
用于：
  1. 验证因果路径是否活跃（未被 Z 阻断）
  2. 检验后门准则（Backdoor Criterion）
  3. 识别有效混淆控制集

三类节点的传播规则：
  链式 Chain:    X → M → Y  — M ∈ Z 时阻断（观测中间节点切断信息流）
  叉式 Fork:     X ← M → Y  — M ∈ Z 时阻断（观测公共原因切断关联）
  对撞 Collider: X → M ← Y  — M ∉ Z 且无后代 ∈ Z 时阻断；M 或后代 ∈ Z 时激活
"""
from collections import deque
from typing import Dict, List, Optional, Set, Tuple


# ── 图遍历辅助 ────────────────────────────────────────────────────────────────

def get_ancestors(bwd: dict, nodes) -> Set[str]:
    """
    返回节点集合的所有祖先（含节点自身）。
    bwd: {node: [(parent, relation, conf, chunk_id), ...]}
    """
    ancestors: Set[str] = set(nodes)
    queue: deque = deque(list(nodes))
    while queue:
        n = queue.popleft()
        for (parent, _, _, _) in bwd.get(n, []):
            if parent not in ancestors:
                ancestors.add(parent)
                queue.append(parent)
    return ancestors


def get_descendants(fwd: dict, node: str) -> Set[str]:
    """
    返回节点的所有后代（不含节点自身）。
    fwd: {node: [(child, relation, conf, chunk_id), ...]}
    """
    descendants: Set[str] = set()
    queue: deque = deque([node])
    while queue:
        n = queue.popleft()
        for (child, _, _, _) in fwd.get(n, []):
            if child not in descendants:
                descendants.add(child)
                queue.append(child)
    return descendants


# ── 核心：Bayes Ball 算法 ──────────────────────────────────────────────────────

def d_separated(
    fwd: dict,
    bwd: dict,
    X: str,
    Y: str,
    Z: Set[str],
) -> bool:
    """
    Bayes Ball 算法：检验 X 与 Y 在给定观测集 Z 下是否 d-分离。

    返回 True  →  X ⊥ Y | Z（d-分离，无活跃路径，条件独立）
    返回 False →  存在活跃路径，X 与 Y 不独立

    球传播规则（state = (节点, 方向)）：
      direction="up"（球从子节点来，朝祖先方向）：
        · V ∉ Z：向所有父节点发 "up"，向所有子节点发 "down"（叉式）
        · V ∈ Z：阻断（被观测的链/叉节点，信息流截断）

      direction="down"（球从父节点来，朝后代方向）：
        · V ∉ Z：向所有子节点发 "down"（链式非对撞，继续传播）
        · V ∈ An(Z)：向所有父节点发 "up"（对撞节点被激活）

    其中 An(Z) = Z 及其所有祖先节点集合。
    """
    if X == Y:
        return False  # 同一节点，路径长度为 0，不独立

    # 预计算 An(Z)：Z 及其祖先（对撞节点激活条件）
    an_Z: Set[str] = get_ancestors(bwd, Z)

    visited: Set[Tuple[str, str]] = set()
    queue: deque = deque([(X, "up"), (X, "down")])

    while queue:
        V, direction = queue.popleft()
        state = (V, direction)
        if state in visited:
            continue
        visited.add(state)

        # 球到达 Y，存在活跃路径
        if V == Y:
            return False

        if direction == "up":
            # 球从子节点来
            if V not in Z:
                # 非观测节点：向父传 up（链/叉前段），向子传 down（叉后段）
                for (parent, _, _, _) in bwd.get(V, []):
                    queue.append((parent, "up"))
                for (child, _, _, _) in fwd.get(V, []):
                    queue.append((child, "down"))
            # V ∈ Z：链/叉被观测，阻断，不传播

        else:  # direction == "down"
            # 球从父节点来
            if V not in Z:
                # 非观测非对撞节点：继续向子传 down
                for (child, _, _, _) in fwd.get(V, []):
                    queue.append((child, "down"))
            # 对撞节点激活条件：V 自身或其后代在 Z 中
            if V in an_Z:
                for (parent, _, _, _) in bwd.get(V, []):
                    queue.append((parent, "up"))

    return True  # 无活跃路径，d-分离成立


# ── 后门准则（Backdoor Criterion） ────────────────────────────────────────────

def satisfies_backdoor(
    fwd: dict,
    bwd: dict,
    X: str,
    Y: str,
    Z: Set[str],
) -> bool:
    """
    检验 Z 是否满足对 (X → Y) 的后门准则（Pearl 2009, Definition 3.3.1）：

    Z 满足后门准则当且仅当：
      条件 1：Z 中没有 X 的后代节点（不控制 X 的下游，避免引入对撞偏差）
      条件 2：Z 阻断所有从 X 到 Y 的后门路径
              （后门路径 = 以指向 X 的箭头开始的路径，即存在混淆）

    条件 2 等价于：在删除 X 所有出边的残缺图 G_{X̄} 中，X 与 Y 在给定 Z 下 d-分离。
    删除 X 出边后，X 到 Y 的正向因果路径被切断，只剩后门路径暴露。
    """
    # 条件 1：Z 不含 X 的后代
    desc_X = get_descendants(fwd, X)
    if Z & desc_X:
        return False

    # 条件 2：在 G_{X̄} 中 d-分离（删除 X 的所有出边）
    fwd_Xbar = {k: list(v) for k, v in fwd.items()}
    fwd_Xbar[X] = []  # 删除 X 所有出边，暴露后门路径
    return d_separated(fwd_Xbar, bwd, X, Y, Z)


def find_backdoor_set(
    fwd: dict,
    bwd: dict,
    X: str,
    Y: str,
) -> Optional[Set[str]]:
    """
    寻找满足后门准则的最小调整集。

    搜索策略（按优先级）：
      1. 空集 ∅：若 X 与 Y 之间不存在混淆变量，空集即满足
      2. X 的直接父节点集：最小化控制范围，阻断直接后门
      3. X 的所有祖先节点集（排除后代）：兜底策略

    返回 None 表示无法识别有效调整集（因果效应不可识别）。
    """
    desc_X = get_descendants(fwd, X)

    # 策略 1：空集
    if satisfies_backdoor(fwd, bwd, X, Y, set()):
        return set()

    # 策略 2：X 的直接父节点（排除 X 的后代，虽然父节点一般不是后代）
    parents_X: Set[str] = {
        parent
        for (parent, _, _, _) in bwd.get(X, [])
        if parent not in desc_X
    }
    if parents_X and satisfies_backdoor(fwd, bwd, X, Y, parents_X):
        return parents_X

    # 策略 3：X 的所有祖先（排除 X 自身和后代）
    ancestors_X = get_ancestors(bwd, {X}) - {X} - desc_X
    if ancestors_X and satisfies_backdoor(fwd, bwd, X, Y, ancestors_X):
        return ancestors_X

    return None  # 无法识别有效调整集
