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
    expected_keywords: List[str]  # Ground truth 关键词列表（用于检索层分析）
    ground_truth: str = ""    # 人工参考答案（完整句子，供 RAGAs 评估用）
    match_mode: str = "any"   # "any"=命中任一即算，"all"=必须全中
    retrieval_keywords: List[str] = field(default_factory=list)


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
        ground_truth="超过规定上班时间30分钟以上视为迟到，提前下班30分钟以上视为早退，按缺勤时间比例扣减相应小时工资。30分钟以内由部门领导根据具体工作情况处理。",
        match_mode="any",
        retrieval_keywords=["迟到", "早退", "考勤", "扣薪", "30分钟"],
    ),
    EvalCase(
        case_id="HB-02",
        doc_source="艾科智汇员工手册",
        section="第五章 年休假",
        question="公司年休假天数如何根据工龄计算？满10年可以享受多少天年假？",
        expected_keywords=["5天", "10天", "15天", "工龄", "年休假"],
        ground_truth="员工累计工作年限满1-3年的，年休假为5天；满3年不满5年的，年休假为10天；满10年的，年休假为15天，后续每工作一年年休假增加一天。年假天数不含国家法定节假日及休息日。",
        match_mode="any",
        retrieval_keywords=["年休假", "年假", "工龄", "累计工作年限"],
    ),
    EvalCase(
        case_id="HB-03",
        doc_source="艾科智汇员工手册",
        section="第五章 病假",
        question="病假期间工资如何发放？工龄不满2年的病假工资比例是多少？",
        expected_keywords=["60%", "二级以上医院", "诊断证明", "病假", "工龄"],
        ground_truth="病假需提供二级以上医院诊断证明。本企业工龄不满2年的，按本人工资的60%计发；满2年不满4年的按70%计发；满4年不满6年的按80%计发；满6年不满8年的按90%计发；满8年及以上的按100%计发。上述标准不得低于杭州市最低工资标准的80%。",
        match_mode="any",
        retrieval_keywords=["病假", "工资", "二级以上医院", "诊断证明"],
    ),
    EvalCase(
        case_id="HB-04",
        doc_source="艾科智汇员工手册",
        section="第八章 绩效考核",
        question="绩效考核优秀等级的分数线是多少？对应绩效奖金比例是多少？",
        expected_keywords=["90-100分", "150%", "优秀", "绩效奖金"],
        ground_truth="优秀等级的分数线为90-100分，对应绩效奖金150%。良好为80-89分，奖金120%；合格为70-79分，奖金100%；待改进为60-69分，奖金80%并安排培训；不合格为60分以下，奖金50%并安排培训。",
        match_mode="any",
        retrieval_keywords=["绩效考核", "优秀", "90", "150%", "奖金"],
    ),
    EvalCase(
        case_id="HB-05",
        doc_source="艾科智汇员工手册",
        section="第十章 AI工具使用规范",
        question="员工使用AI工具时，哪些内容严禁输入第三方AI系统？",
        expected_keywords=["商业秘密", "客户隐私", "核心数据", "第三方AI"],
        ground_truth="严禁将公司核心数据、商业秘密、客户隐私信息输入第三方AI工具。涉及客户数据、财务信息、人事资料、技术专利等敏感内容时，须使用公司内部部署的AI系统，严禁使用未获公司授权的AI工具处理工作内容，特别是境外AI服务。",
        match_mode="any",
        retrieval_keywords=["AI工具", "第三方", "严禁", "商业秘密", "客户隐私"],
    ),
    EvalCase(
        case_id="HB-06",
        doc_source="艾科智汇员工手册",
        section="第十三章 竞业限制",
        question="竞业限制条款的最长期限是多少？离职后的补偿标准是什么？",
        expected_keywords=["不超过2年", "30%", "最低工资标准", "竞业限制"],
        ground_truth="对高级管理人员、高级技术人员和其他负有保密义务的人员，公司可约定离职后不超过2年的竞业限制条款。竞业限制期间，公司将按月支付经济补偿，标准不低于离职前12个月平均工资的30%，且不低于杭州市最低工资标准。",
        match_mode="any",
        retrieval_keywords=["竞业限制", "2年", "30%", "补偿", "保密义务"],
    ),
    EvalCase(
        case_id="HB-07",
        doc_source="艾科智汇员工手册",
        section="第四章 加班管理",
        question="法定节假日加班工资标准是工资的几倍？工作日加班如何计算？",
        expected_keywords=["300%", "150%", "200%", "法定节假日", "加班工资"],
        ground_truth="工作日延长工作时间，支付不低于工资150%的加班工资或补休时间。休息日加班，支付不低于工资200%的加班工资或补休时间。法定节假日加班，支付不低于工资300%的加班工资或补休时间。",
        match_mode="any",
        retrieval_keywords=["加班", "法定节假日", "300%", "150%", "工资"],
    ),
    EvalCase(
        case_id="HB-08",
        doc_source="艾科智汇员工手册",
        section="第二章 反歧视举报机制",
        question="员工举报歧视行为后，公司应在几个工作日内调查处理？",
        expected_keywords=["10个工作日", "complaints@aike-zhihui.com", "保密", "举报"],
        ground_truth="员工可通过公司反歧视举报渠道（complaints@aike-zhihui.com或人力资源部）进行举报。公司将对举报内容保密，并在10个工作日内调查处理。",
        match_mode="any",
        retrieval_keywords=["歧视", "举报", "工作日", "调查", "保密"],
    ),
    EvalCase(
        case_id="HB-09",
        doc_source="艾科智汇员工手册",
        section="第十三章 离职管理",
        question="员工离职需要提前多少天提交书面离职申请？经济补偿金如何计算？",
        expected_keywords=["30天", "每满一年一个月工资", "经济补偿金", "书面离职"],
        ground_truth="员工解除劳动合同应提前30天提交书面离职申请。经济补偿金按工作年限计算，每满一年支付一个月工资；六个月以上不满一年的按一年计算；不满六个月的支付半个月工资。",
        match_mode="any",
        retrieval_keywords=["离职", "30天", "书面", "经济补偿金", "工作年限"],
    ),
    EvalCase(
        case_id="HB-10",
        doc_source="艾科智汇员工手册",
        section="第六章 薪酬调整",
        question="公司年度薪酬调整在每年几月进行？薪酬调整的依据是什么？",
        expected_keywords=["3月", "绩效考核结果", "年度调薪", "公司业绩"],
        ground_truth="年度调薪每年3月进行，根据绩效考核结果和公司业绩决定。晋升调薪在职位晋升时按新职位薪酬标准调整。对重大贡献的员工可申请特殊调薪。薪酬调整遵循公平、透明原则，不低于当地最低工资标准调整幅度。",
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
        ground_truth="CCE作为整个多智能体系统的中央协调器，利用大语言模型的语义理解与推理能力，实现任务的智能解析、动态分解、最优调度、冲突消解、结果整合以及可解释化报告生成。具体包括：任务理解与上下文构建、基于约束的智能规划、动态优化调度、多智能体协同管理、冲突检测与消解、结果整合与可解释化。",
        match_mode="any",
        retrieval_keywords=["认知协同核心", "CCE", "任务", "调度", "冲突"],
    ),
    EvalCase(
        case_id="PT-02",
        doc_source="医药企业智能体发明专利说明书",
        section="架构第1层 - 组织架构解析层",
        question="组织架构知识图谱（OrgKG）如何从RACI矩阵和岗位说明书中构建？",
        expected_keywords=["节点", "边", "reports_to", "LayoutLM", "OrgKG", "RACI"],
        ground_truth="系统从HR系统API、企业门户、Visio/PDF组织图文件、岗位说明书文档、RACI矩阵表格中读取原始信息，采用融合计算机视觉与自然语言处理的多模态模型（如LayoutLM系列）进行智能解析，将结果构建为OrgKG存储于图数据库。节点包含部门/岗位的元数据（如ID、名称、职责描述文本、语义嵌入向量），边包含关系类型（如reports_to、is_responsible_for、has_approval_authority_over）及属性（如审批阈值、生效时间）。",
        match_mode="any",
        retrieval_keywords=["OrgKG", "RACI", "组织架构", "知识图谱", "LayoutLM"],
    ),
    EvalCase(
        case_id="PT-03",
        doc_source="医药企业智能体发明专利说明书",
        section="架构第3层 - 领域专业化智能体",
        question="系统使用了哪些专业财务智能体？研发财务Agent的主要职责是什么？",
        expected_keywords=["CRO费用", "临床试验", "ROI", "研发财务", "智能体"],
        ground_truth="系统包含研发财务Agent、制造成本Agent、商业财务Agent、税务Agent、审计Agent、财务报告Agent、预算预测Agent和风险管理Agent。研发财务Agent专注于临床试验成本管理、CRO（合同研究组织）费用分析、研发项目投资回报率（ROI）测算。",
        match_mode="any",
        retrieval_keywords=["研发财务", "制造成本", "商业财务", "税务", "审计", "CRO"],
    ),
    EvalCase(
        case_id="PT-04",
        doc_source="医药企业智能体发明专利说明书",
        section="核心机制 - RAG架构设计",
        question="发明中RAG向量数据库的数据来源包含哪些内容？",
        expected_keywords=["SOP", "合同", "ERP", "PharmaKG", "向量数据库"],
        ground_truth="专用向量数据库的数据来源包括：企业官方制度、SOP（标准操作规程）、历史审计报告、已签批的合同关键条款；从ERP、EPM等系统抽取的经过核验的关键财务指标历史数据与元数据；来自PharmaKG和OrgKG的实体与关系事实；既往任务中经人工确认或系统验证为正确的分析结论与推理链。",
        match_mode="any",
        retrieval_keywords=["向量数据库", "RAG", "SOP", "合同", "ERP", "PharmaKG"],
    ),
    EvalCase(
        case_id="PT-05",
        doc_source="医药企业智能体发明专利说明书",
        section="核心机制 - 防幻觉控制",
        question="系统如何实现防幻觉控制？输出审核流程包含哪些步骤？",
        expected_keywords=["事实核验", "证据ID", "分歧仲裁", "防幻觉", "输出审核"],
        ground_truth="防幻觉与一致性保障流程包括四个环节：输入验证——Agent处理数据前与向量数据库中的基准数据进行一致性校验；过程追溯——每个关键推理步骤都要求先检索支持或反驳的证据并将证据ID记录在推理链中；输出审核——CCE将各Agent输出中的关键断言再次作为查询检索向量数据库和原始业务系统进行事实核验；分歧仲裁——当不同Agent基于不同证据得出分歧结论时，优先采纳更强、更直接证据支持的结论。",
        match_mode="any",
        retrieval_keywords=["防幻觉", "幻觉", "事实核验", "证据", "分歧", "仲裁"],
    ),
    EvalCase(
        case_id="PT-06",
        doc_source="医药企业智能体发明专利说明书",
        section="架构第3层 - 审计Agent",
        question="审计Agent通过什么算法识别潜在的舞弊行为？",
        expected_keywords=["异常检测算法", "虚假报销", "利益冲突", "审计"],
        ground_truth="审计Agent利用异常检测算法识别潜在的舞弊行为（如虚假报销、利益冲突采购），并执行自动化控制测试。",
        match_mode="any",
        retrieval_keywords=["审计", "舞弊", "异常检测", "虚假报销", "利益冲突"],
    ),
    EvalCase(
        case_id="PT-07",
        doc_source="医药企业智能体发明专利说明书",
        section="背景技术 - 传统ERP局限",
        question="与传统ERP系统相比，本发明系统的核心优势是什么？",
        expected_keywords=["组织智能", "自适应", "审批链", "数据孤岛", "ERP"],
        ground_truth="传统ERP系统存在以下局限：缺乏组织智能，无法理解企业组织架构的动态语义，导致职责与任务脱节、风险定位困难、审批链僵化、系统自适应能力缺失；存在数据孤岛与信息割裂，研发/生产/商业/财务数据分属不同系统缺乏语义层整合。本发明通过引入组织架构解析与OrgKG构建赋予系统组织智能，通过多智能体协作实现跨系统数据实时整合，通过RAG框架确保输出准确可审计，实现了组织层级的智能财务决策与流程自适应。",
        match_mode="any",
        retrieval_keywords=["ERP", "传统", "局限", "组织智能", "审批链", "数据孤岛"],
    ),
    EvalCase(
        case_id="PT-08",
        doc_source="医药企业智能体发明专利说明书",
        section="系统方法步骤5 - 多智能体协同推理",
        question="步骤5多智能体协同推理中，RAG增强流程包含哪几个子步骤？",
        expected_keywords=["检索查询", "支持性证据", "来源ID", "中间结论", "步骤5"],
        ground_truth="各Agent在生成结论性输出前均调用RAG流程，包含四个子步骤：1.根据当前分析状态形成检索查询；2.从向量数据库中检索支持性证据；3.将证据与分析数据结合生成有据可依的中间结论或报告片段；4.记录所用证据的来源ID。Agent间通过CCE协调进行必要的信息交换与中间结果共享。",
        match_mode="any",
        retrieval_keywords=["步骤5", "多智能体", "协同推理", "检索查询", "证据", "来源"],
    ),
    EvalCase(
        case_id="PT-09",
        doc_source="医药企业智能体发明专利说明书",
        section="架构第4层 - 数据集成与治理层",
        question="本发明的数据集成与治理层的连接器框架支持哪些系统？",
        expected_keywords=["SAP", "Oracle", "ERP", "CRM", "SCM", "MES"],
        ground_truth="连接器框架提供标准API适配器与消息队列接口，连接企业内部ERP（如SAP、Oracle）、CRM、SCM、MES、HR等核心业务系统。",
        match_mode="any",
        retrieval_keywords=["数据集成", "连接器", "SAP", "Oracle", "CRM", "SCM"],
    ),
    EvalCase(
        case_id="PT-10",
        doc_source="医药企业智能体发明专利说明书",
        section="知识图谱融合层 - PharmaKG与OrgKG融合",
        question="PharmaKG与OrgKG如何通过实体对齐进行知识融合？",
        expected_keywords=["临床稽查规范", "质量保证部", "关系推理", "实体对齐", "PharmaKG"],
        ground_truth="知识图谱融合层由双知识图谱协同组成：PharmaKG整合医药行业法规（如GxP、FDA/EMA/NMPA指南）、药品研发知识、市场准入政策、供应链标准等；OrgKG存储组织架构信息。两个图谱通过实体对齐（如将PharmaKG中的'临床稽查规范'与OrgKG中的'质量保证部'职责关联）和关系推理，形成支持复杂决策的联合知识网络。",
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
        ground_truth="The RAG-enhanced configuration achieved the highest win rate at 51.2%, compared to 48.3% for Single-Agent and 48.9% for Multi-Agent. The improvement of RAG vs Single-Agent in win rate is +6.0%. While the total number of trades was slightly lower (86 vs 89-90), the quality of trades was significantly better, with average profit per trade more than doubling.",
        match_mode="any",
        retrieval_keywords=["win rate", "51.2", "48.3", "RAG-enhanced", "single-agent"],
    ),
    EvalCase(
        case_id="AQ-02",
        doc_source="AIQF_RAG",
        section="Section 3.2 - 数据处理与技术指标",
        question="系统使用了哪些技术指标？Bollinger Bands的参数设置是什么？",
        expected_keywords=["20-day", "standard deviation", "RSI", "Bollinger Bands", "14-day"],
        ground_truth="The system uses trend indicators including 5-day, 10-day, and 20-day Simple Moving Averages and 12-day and 26-day Exponential Moving Averages. Momentum oscillators include 14-day RSI and MACD with 12-day, 26-day EMAs and 9-day signal line. Bollinger Bands are calculated using a 20-day moving average with ±2 standard deviation bands. Volume analysis uses 5-day and 20-day volume moving averages.",
        match_mode="any",
        retrieval_keywords=["Bollinger Bands", "RSI", "MACD", "moving average", "technical"],
    ),
    EvalCase(
        case_id="AQ-03",
        doc_source="AIQF_RAG",
        section="Section 4.3.1 - RAG Agent训练架构",
        question="RAG Agent使用了什么训练架构来区分相关和不相关知识检索？",
        expected_keywords=["SimCSE", "contrastive learning", "cosine similarity", "RAG Agent"],
        ground_truth="The RAG Agent receives specialized training through contrastive learning frameworks, particularly the SimCSE architecture, which trains the system to distinguish between relevant and irrelevant knowledge retrievals. Training pairs consist of market context embeddings matched with corresponding knowledge chunks, with negative examples constructed through systematic sampling of unrelated content. The training objective minimizes contrastive loss to align retrieval mechanisms with current market conditions.",
        match_mode="any",
        retrieval_keywords=["SimCSE", "contrastive", "RAG Agent", "training", "retrieval"],
    ),
    EvalCase(
        case_id="AQ-04",
        doc_source="AIQF_RAG",
        section="Section 4.2.2 - Hallucination Suppression Pipeline",
        question="Hallucination suppression pipeline包含哪三个阶段？",
        expected_keywords=["pre-retrieval", "retrieval stage", "post-retrieval", "hallucination"],
        ground_truth="The hallucination suppression pipeline consists of three stages: the pre-retrieval phase where market context encodings are matched against document embeddings through similarity metrics; the retrieval stage which incorporates confidence scoring based on cosine similarity between query vectors and knowledge chunks and discards content below the threshold; and the post-retrieval phase where generated trading signals undergo automated fact-checking against retrieved knowledge using rule-based validation protocols.",
        match_mode="any",
        retrieval_keywords=["hallucination", "suppression", "pre-retrieval", "post-retrieval"],
    ),
    EvalCase(
        case_id="AQ-05",
        doc_source="AIQF_RAG",
        section="Section 3.1 - 数据来源",
        question="实验数据的时间范围是什么？使用了哪两种数据来源？",
        expected_keywords=["January 1, 2024", "July 19, 2024", "synthetic equity", "ragFile.txt"],
        ground_truth="The experimental framework utilizes two primary data sources: synthetic financial market data and a structured quantitative trading knowledge base. The synthetic equity dataset spans from January 1, 2024, to July 19, 2024, containing complete daily market data. The knowledge base incorporates curated quantitative trading principles from 'ragFile.txt', organized into technical analysis methodologies, risk management frameworks, trading strategy templates, and market regime adaptation guidelines.",
        match_mode="any",
        retrieval_keywords=["data source", "synthetic", "2024", "ragFile", "knowledge base"],
    ),
    EvalCase(
        case_id="AQ-06",
        doc_source="AIQF_RAG",
        section="Table 2 - 风险管理效果",
        question="RAG系统的最大单笔亏损是多少？相比Multi-Agent降低了多少？",
        expected_keywords=["0.6676%", "1.0100%", "34%", "maximum", "loss"],
        ground_truth="The RAG system's maximum single loss was -0.6676%, compared to -1.0100% for Multi-Agent and -0.7807% for Single-Agent. The RAG system achieved 34% lower maximum loss than Multi-Agent. It also had significantly fewer large losses (>0.5%): only 5 compared to 11 for Multi-Agent and 8 for Single-Agent.",
        match_mode="any",
        retrieval_keywords=["maximum loss", "0.6676", "1.0100", "risk", "drawdown"],
    ),
    EvalCase(
        case_id="AQ-07",
        doc_source="AIQF_RAG",
        section="Section 4.3.2 - RAG系统训练与微调",
        question="EnhancedRAG系统的相似度阈值是多少？如何通过训练确定的？",
        expected_keywords=["0.1", "F1-score", "0.82", "grid search", "threshold"],
        ground_truth="The optimal similarity threshold is 0.1, determined through systematic grid search across validation query sets during the relevance threshold calibration phase. This threshold balances recall and precision metrics, achieving an F1-score of 0.82 on specialized financial question-answering validation sets.",
        match_mode="any",
        retrieval_keywords=["threshold", "0.1", "F1-score", "grid search", "EnhancedRAG"],
    ),
    EvalCase(
        case_id="AQ-08",
        doc_source="AIQF_RAG",
        section="Section 6 - 局限性与未来工作",
        question="论文指出当前研究的局限性是什么？未来工作方向有哪些？",
        expected_keywords=["synthetic data", "single-asset", "multi-asset portfolios", "limitations"],
        ground_truth="Limitations include: reliance on synthetic equity data that may not fully capture real-market complexities such as execution slippage and liquidity constraints; single-asset focus limiting generalizability; knowledge base's limited coverage of macroeconomic factors; simplified backtesting not accounting for transaction costs; and relatively short testing period. Future work should expand to multi-asset portfolios with real market data, enhance the knowledge base to incorporate fundamental analysis and macroeconomic frameworks, develop meta-learning agents for adaptive strategy optimization, implement advanced market regime detection, and create ensemble RAG systems.",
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
