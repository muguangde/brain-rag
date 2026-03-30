"""
RAG 评估测试数据集。
覆盖三篇文档：
  - 艾科智汇员工手册
  - 医药企业智能体发明专利说明书
  - AIQF_RAG（量化金融多智能体RAG论文）

设计原则：
  1. 问题中包含文档原文关键词，便于稠密+稀疏检索均能命中。
  2. expected_keywords 列表覆盖 ground truth chunk 中的关键信息点。
  3. match_mode="any"：命中任意一个关键词即视为 relevant；
     match_mode="all"：必须命中全部关键词（用于精确答案验证）。
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class EvalCase:
    """单条评估案例。"""
    case_id: str
    doc_source: str           # 来源文档名称（用于分组统计）
    section: str              # 所属章节/小节
    question: str             # 提问文本（含关键词）
    expected_keywords: List[str]  # Ground truth 关键词列表
    match_mode: str = "any"   # "any"=命中任一即算，"all"=必须全中
    retrieval_keywords: List[str] = field(default_factory=list)
    # retrieval_keywords: 用于在 mock 检索中判断 chunk 是否相关的关键词
    # 若为空则回退到 expected_keywords


# ---------------------------------------------------------------------------
# 文档1：艾科智汇员工手册（10题）
# ---------------------------------------------------------------------------
HANDBOOK_CASES: List[EvalCase] = [
    EvalCase(
        case_id="HB-01",
        doc_source="艾科智汇员工手册",
        section="第四章 考勤制度",
        question="员工迟到超过多少分钟会按缺勤时间扣薪？早退规定是什么？",
        expected_keywords=["30分钟", "缺勤时间", "比例扣减", "早退"],
        match_mode="any",
        retrieval_keywords=["迟到", "早退", "考勤", "扣薪", "30分钟"],
    ),
    EvalCase(
        case_id="HB-02",
        doc_source="艾科智汇员工手册",
        section="第五章 年休假",
        question="公司年休假天数如何根据工龄计算？满10年可以享受多少天年假？",
        expected_keywords=["5天", "10天", "15天", "工龄", "年休假"],
        match_mode="any",
        retrieval_keywords=["年休假", "年假", "工龄", "累计工作年限"],
    ),
    EvalCase(
        case_id="HB-03",
        doc_source="艾科智汇员工手册",
        section="第五章 病假",
        question="病假期间工资如何发放？工龄不满2年的病假工资比例是多少？",
        expected_keywords=["60%", "二级以上医院", "诊断证明", "病假", "工龄"],
        match_mode="any",
        retrieval_keywords=["病假", "工资", "二级以上医院", "诊断证明"],
    ),
    EvalCase(
        case_id="HB-04",
        doc_source="艾科智汇员工手册",
        section="第八章 绩效考核",
        question="绩效考核优秀等级的分数线是多少？对应绩效奖金比例是多少？",
        expected_keywords=["90-100分", "150%", "优秀", "绩效奖金"],
        match_mode="any",
        retrieval_keywords=["绩效考核", "优秀", "90", "150%", "奖金"],
    ),
    EvalCase(
        case_id="HB-05",
        doc_source="艾科智汇员工手册",
        section="第十章 AI工具使用规范",
        question="员工使用AI工具时，哪些内容严禁输入第三方AI系统？",
        expected_keywords=["商业秘密", "客户隐私", "核心数据", "第三方AI"],
        match_mode="any",
        retrieval_keywords=["AI工具", "第三方", "严禁", "商业秘密", "客户隐私"],
    ),
    EvalCase(
        case_id="HB-06",
        doc_source="艾科智汇员工手册",
        section="第十三章 竞业限制",
        question="竞业限制条款的最长期限是多少？离职后的补偿标准是什么？",
        expected_keywords=["不超过2年", "30%", "最低工资标准", "竞业限制"],
        match_mode="any",
        retrieval_keywords=["竞业限制", "2年", "30%", "补偿", "保密义务"],
    ),
    EvalCase(
        case_id="HB-07",
        doc_source="艾科智汇员工手册",
        section="第四章 加班管理",
        question="法定节假日加班工资标准是工资的几倍？工作日加班如何计算？",
        expected_keywords=["300%", "150%", "200%", "法定节假日", "加班工资"],
        match_mode="any",
        retrieval_keywords=["加班", "法定节假日", "300%", "150%", "工资"],
    ),
    EvalCase(
        case_id="HB-08",
        doc_source="艾科智汇员工手册",
        section="第二章 反歧视举报机制",
        question="员工举报歧视行为后，公司应在几个工作日内调查处理？",
        expected_keywords=["10个工作日", "complaints@aike-zhihui.com", "保密", "举报"],
        match_mode="any",
        retrieval_keywords=["歧视", "举报", "工作日", "调查", "保密"],
    ),
    EvalCase(
        case_id="HB-09",
        doc_source="艾科智汇员工手册",
        section="第十三章 离职管理",
        question="员工离职需要提前多少天提交书面离职申请？经济补偿金如何计算？",
        expected_keywords=["30天", "每满一年一个月工资", "经济补偿金", "书面离职"],
        match_mode="any",
        retrieval_keywords=["离职", "30天", "书面", "经济补偿金", "工作年限"],
    ),
    EvalCase(
        case_id="HB-10",
        doc_source="艾科智汇员工手册",
        section="第六章 薪酬调整",
        question="公司年度薪酬调整在每年几月进行？薪酬调整的依据是什么？",
        expected_keywords=["3月", "绩效考核结果", "年度调薪", "公司业绩"],
        match_mode="any",
        retrieval_keywords=["薪酬调整", "调薪", "3月", "绩效考核", "年度"],
    ),
]


# ---------------------------------------------------------------------------
# 文档2：医药企业智能体发明专利说明书（10题）
# ---------------------------------------------------------------------------
PATENT_CASES: List[EvalCase] = [
    EvalCase(
        case_id="PT-01",
        doc_source="医药企业智能体发明专利说明书",
        section="发明内容 - 认知协同核心",
        question="系统中认知协同核心（CCE）的主要功能是什么？",
        expected_keywords=["任务解析", "动态分解", "调度", "冲突消解", "CCE"],
        match_mode="any",
        retrieval_keywords=["认知协同核心", "CCE", "任务", "调度", "冲突"],
    ),
    EvalCase(
        case_id="PT-02",
        doc_source="医药企业智能体发明专利说明书",
        section="架构第1层 - 组织架构解析层",
        question="组织架构知识图谱（OrgKG）如何从RACI矩阵和岗位说明书中构建？",
        expected_keywords=["节点", "边", "reports_to", "LayoutLM", "OrgKG", "RACI"],
        match_mode="any",
        retrieval_keywords=["OrgKG", "RACI", "组织架构", "知识图谱", "LayoutLM"],
    ),
    EvalCase(
        case_id="PT-03",
        doc_source="医药企业智能体发明专利说明书",
        section="架构第3层 - 领域专业化智能体",
        question="系统使用了哪些专业财务智能体？研发财务Agent的主要职责是什么？",
        expected_keywords=["CRO费用", "临床试验", "ROI", "研发财务", "智能体"],
        match_mode="any",
        retrieval_keywords=["研发财务", "制造成本", "商业财务", "税务", "审计", "CRO"],
    ),
    EvalCase(
        case_id="PT-04",
        doc_source="医药企业智能体发明专利说明书",
        section="核心机制 - RAG架构设计",
        question="发明中RAG向量数据库的数据来源包含哪些内容？",
        expected_keywords=["SOP", "合同", "ERP", "PharmaKG", "向量数据库"],
        match_mode="any",
        retrieval_keywords=["向量数据库", "RAG", "SOP", "合同", "ERP", "PharmaKG"],
    ),
    EvalCase(
        case_id="PT-05",
        doc_source="医药企业智能体发明专利说明书",
        section="核心机制 - 防幻觉控制",
        question="系统如何实现防幻觉控制？输出审核流程包含哪些步骤？",
        expected_keywords=["事实核验", "证据ID", "分歧仲裁", "防幻觉", "输出审核"],
        match_mode="any",
        retrieval_keywords=["防幻觉", "幻觉", "事实核验", "证据", "分歧", "仲裁"],
    ),
    EvalCase(
        case_id="PT-06",
        doc_source="医药企业智能体发明专利说明书",
        section="架构第3层 - 审计Agent",
        question="审计Agent通过什么算法识别潜在的舞弊行为？",
        expected_keywords=["异常检测算法", "虚假报销", "利益冲突", "审计"],
        match_mode="any",
        retrieval_keywords=["审计", "舞弊", "异常检测", "虚假报销", "利益冲突"],
    ),
    EvalCase(
        case_id="PT-07",
        doc_source="医药企业智能体发明专利说明书",
        section="背景技术 - 传统ERP局限",
        question="与传统ERP系统相比，本发明系统的核心优势是什么？",
        expected_keywords=["组织智能", "自适应", "审批链", "数据孤岛", "ERP"],
        match_mode="any",
        retrieval_keywords=["ERP", "传统", "局限", "组织智能", "审批链", "数据孤岛"],
    ),
    EvalCase(
        case_id="PT-08",
        doc_source="医药企业智能体发明专利说明书",
        section="系统方法步骤5 - 多智能体协同推理",
        question="步骤5多智能体协同推理中，RAG增强流程包含哪几个子步骤？",
        expected_keywords=["检索查询", "支持性证据", "来源ID", "中间结论", "步骤5"],
        match_mode="any",
        retrieval_keywords=["步骤5", "多智能体", "协同推理", "检索查询", "证据", "来源"],
    ),
    EvalCase(
        case_id="PT-09",
        doc_source="医药企业智能体发明专利说明书",
        section="架构第4层 - 数据集成与治理层",
        question="本发明的数据集成与治理层的连接器框架支持哪些系统？",
        expected_keywords=["SAP", "Oracle", "ERP", "CRM", "SCM", "MES"],
        match_mode="any",
        retrieval_keywords=["数据集成", "连接器", "SAP", "Oracle", "CRM", "SCM"],
    ),
    EvalCase(
        case_id="PT-10",
        doc_source="医药企业智能体发明专利说明书",
        section="知识图谱融合层 - PharmaKG与OrgKG融合",
        question="PharmaKG与OrgKG如何通过实体对齐进行知识融合？",
        expected_keywords=["临床稽查规范", "质量保证部", "关系推理", "实体对齐", "PharmaKG"],
        match_mode="any",
        retrieval_keywords=["PharmaKG", "OrgKG", "实体对齐", "融合", "关系推理"],
    ),
]


# ---------------------------------------------------------------------------
# 文档3：AIQF_RAG 量化金融多智能体RAG论文（8题）
# ---------------------------------------------------------------------------
AIQF_CASES: List[EvalCase] = [
    EvalCase(
        case_id="AQ-01",
        doc_source="AIQF_RAG",
        section="Section 5.1 - 实验结果概览",
        question="RAG-enhanced multi-agent系统的win rate是多少？与single-agent相比提升了多少？",
        expected_keywords=["51.2%", "48.3%", "6.0%", "win rate", "RAG-enhanced"],
        match_mode="any",
        retrieval_keywords=["win rate", "51.2", "48.3", "RAG-enhanced", "single-agent"],
    ),
    EvalCase(
        case_id="AQ-02",
        doc_source="AIQF_RAG",
        section="Section 3.2 - 数据处理与技术指标",
        question="系统使用了哪些技术指标？Bollinger Bands的参数设置是什么？",
        expected_keywords=["20-day", "standard deviation", "RSI", "Bollinger Bands", "14-day"],
        match_mode="any",
        retrieval_keywords=["Bollinger Bands", "RSI", "MACD", "moving average", "technical"],
    ),
    EvalCase(
        case_id="AQ-03",
        doc_source="AIQF_RAG",
        section="Section 4.3.1 - RAG Agent训练架构",
        question="RAG Agent使用了什么训练架构来区分相关和不相关知识检索？",
        expected_keywords=["SimCSE", "contrastive learning", "cosine similarity", "RAG Agent"],
        match_mode="any",
        retrieval_keywords=["SimCSE", "contrastive", "RAG Agent", "training", "retrieval"],
    ),
    EvalCase(
        case_id="AQ-04",
        doc_source="AIQF_RAG",
        section="Section 4.2.2 - Hallucination Suppression Pipeline",
        question="Hallucination suppression pipeline包含哪三个阶段？",
        expected_keywords=["pre-retrieval", "retrieval stage", "post-retrieval", "hallucination"],
        match_mode="any",
        retrieval_keywords=["hallucination", "suppression", "pre-retrieval", "post-retrieval"],
    ),
    EvalCase(
        case_id="AQ-05",
        doc_source="AIQF_RAG",
        section="Section 3.1 - 数据来源",
        question="实验数据的时间范围是什么？使用了哪两种数据来源？",
        expected_keywords=["January 1, 2024", "July 19, 2024", "synthetic equity", "ragFile.txt"],
        match_mode="any",
        retrieval_keywords=["data source", "synthetic", "2024", "ragFile", "knowledge base"],
    ),
    EvalCase(
        case_id="AQ-06",
        doc_source="AIQF_RAG",
        section="Table 2 - 风险管理效果",
        question="RAG系统的最大单笔亏损是多少？相比Multi-Agent降低了多少？",
        expected_keywords=["0.6676%", "1.0100%", "34%", "maximum", "loss"],
        match_mode="any",
        retrieval_keywords=["maximum loss", "0.6676", "1.0100", "risk", "drawdown"],
    ),
    EvalCase(
        case_id="AQ-07",
        doc_source="AIQF_RAG",
        section="Section 4.3.2 - RAG系统训练与微调",
        question="EnhancedRAG系统的相似度阈值是多少？如何通过训练确定的？",
        expected_keywords=["0.1", "F1-score", "0.82", "grid search", "threshold"],
        match_mode="any",
        retrieval_keywords=["threshold", "0.1", "F1-score", "grid search", "EnhancedRAG"],
    ),
    EvalCase(
        case_id="AQ-08",
        doc_source="AIQF_RAG",
        section="Section 6 - 局限性与未来工作",
        question="论文指出当前研究的局限性是什么？未来工作方向有哪些？",
        expected_keywords=["synthetic data", "single-asset", "multi-asset portfolios", "limitations"],
        match_mode="any",
        retrieval_keywords=["limitations", "synthetic", "single-asset", "future", "multi-asset"],
    ),
]


# ---------------------------------------------------------------------------
# 全量数据集
# ---------------------------------------------------------------------------
ALL_CASES: List[EvalCase] = HANDBOOK_CASES + PATENT_CASES + AIQF_CASES


def get_cases_by_doc(doc_source: str) -> List[EvalCase]:
    """按文档名称过滤案例。"""
    return [c for c in ALL_CASES if c.doc_source == doc_source]


def get_case_by_id(case_id: str) -> EvalCase:
    """按 case_id 获取单条案例，不存在时抛出 KeyError。"""
    for c in ALL_CASES:
        if c.case_id == case_id:
            return c
    raise KeyError(f"EvalCase not found: {case_id}")


DOC_SOURCES = list({c.doc_source for c in ALL_CASES})
