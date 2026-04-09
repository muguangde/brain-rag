"""
用户权限映射。

字段说明：
  dept_id     : 用户所属部门，用于 Milvus Layer 1 预过滤（决定检索范围）
  access_tags : 用户可访问的文档标签列表，用于 Python Layer 2 细粒度权限过滤
  ner_level   : NER 脱敏等级（"none" / "partial" / "full"）
               none    - 不脱敏（默认）
               partial - 仅脱敏手机号/身份证/银行卡
               full    - 所有实体均脱敏（人名/地址/组织名 + 结构化字段）
  name        : 用户显示名（可选）
  dept_name   : 部门显示名（可选）

dept_id="*" 表示超管，跳过所有过滤。
用户 access_tags 只放部门标签，不需要 "public"；
"public" 仅在文档入库时打标，过滤逻辑中自动对含 "public" 的文档放行。

TODO: 生产环境中此静态映射应替换为企业人事/IAM 系统的动态同步接口，例如：
  - 对接 LDAP / Active Directory 获取用户部门信息
  - 对接企业微信 / 钉钉 / Okta 等 IdP 的用户组权限
  - get_perm() 改为实时查询权限服务，加本地 TTL 缓存（如 Redis）
  当前所有用户数据均为 PoC Mock，仅用于演示权限守卫流程。
"""
from typing import Dict

# ============================================================
# Mock 数据（PoC 演示用）
# 生产环境替换为从企业人事/IAM 系统动态加载
# ============================================================
USER_PERMISSIONS: Dict[str, dict] = {
    "default": {"dept_id": "*", "access_tags": [], "ner_level": "none"},
    # --- Mock 人员 ---
    "lihl": {
        "dept_id": "tech",
        "access_tags": ["tech"],
        "ner_level": "none",
        "name": "李华林",
        "dept_name": "技术部",
    },
    "max": {
        "dept_id": "finance",
        "access_tags": ["finance"],
        "ner_level": "full",
        "name": "马鑫",
        "dept_name": "财务部",
    },
}

# --- Mock 部门级别权限（按部门名自动生成，生产环境由 IAM 系统提供）---
for _dept in ("research", "hr", "it", "legal", "ops", "admin", "product", "tech", "finance"):
    if _dept not in USER_PERMISSIONS:
        USER_PERMISSIONS[_dept] = {
            "dept_id": _dept,
            "access_tags": [_dept],
            "ner_level": "none",
        }


def get_perm(user_id: str) -> dict:
    """获取用户权限配置，未知用户回退到 default。
    生产环境可在此处接入权限服务查询，并加 TTL 缓存。
    """
    return USER_PERMISSIONS.get(user_id, USER_PERMISSIONS["default"])
