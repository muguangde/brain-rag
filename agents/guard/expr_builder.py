"""
Guard Agent: 构建 Milvus 预过滤表达式（Layer 1）。

允许检索的 dept_id 范围：
  - 用户自己的部门（如 "tech"）
  - "public"  — 明确标记为跨部门公开的文档
  - "default" — 历史入库未指定部门的文档（视为全员可查）

真正的细粒度权限由 access_tags 后过滤（Layer 2）决定。
"""
from typing import Optional

from .permissions import get_perm

# 永远对所有用户开放的 dept_id，无需部门限制即可检索
_PUBLIC_DEPTS = {"public", "default"}


def guard_build_expr(user_id: str) -> Optional[str]:
    """根据 user_id 构建 Milvus 过滤表达式。dept_id='*' 表示不过滤。"""
    perm = get_perm(user_id)
    dept = perm["dept_id"]
    if dept == "*" or not dept:
        return None
    open_depts = sorted(_PUBLIC_DEPTS | {dept})
    in_list = ", ".join(f'"{d}"' for d in open_depts)
    return f"dept_id in [{in_list}]"
