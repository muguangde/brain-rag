"""
9篇新增医药文档 27题精选测试集（dataset3）。

设计原则：
  1. 每篇文档选 3 个简单问题（非复合、非子问题分解）
  2. 问题中包含原文可命中的关键词
  3. ground_truth 直接摘抄/改写自原文，确保准确
"""
from dataclasses import dataclass
from typing import List


@dataclass
class EvalCase3:
    case_id: str
    doc_source: str
    question: str
    ground_truth: str


MED_CASES_V3: List[EvalCase3] = [
    # ── 1. RAG in Medicine Scoping Review ───────────────────────────────────
    EvalCase3(
        case_id="D3-RAG-01",
        doc_source="1_RAG_in_Medicine_Scoping_Review",
        question="在医学RAG研究中，稠密检索(dense retrieval)的使用比例是多少？",
        ground_truth="稠密检索在被纳入的研究中占据主导地位，有189项研究(84.38%)采用了稠密检索方法。相比之下，稀疏检索仅在11项研究(4.91%)中使用，混合检索方法在24项研究(10.71%)中使用。",
    ),
    EvalCase3(
        case_id="D3-RAG-02",
        doc_source="1_RAG_in_Medicine_Scoping_Review",
        question="在251项医学RAG研究中，哪个医学专科的研究数量最多？",
        ground_truth="内科(Internal Medicine)占据最突出的位置，有48项研究。此外，精神病学与神经病学(Psychiatry and Neurology)有24项研究，放射学(Radiology)有22项研究。",
    ),
    EvalCase3(
        case_id="D3-RAG-03",
        doc_source="1_RAG_in_Medicine_Scoping_Review",
        question="在医学RAG研究中，专有LLM(proprietary LLMs)和开源LLM(open-weight LLMs)的使用比例分别是多少？",
        ground_truth="专有LLM是使用最广泛的，出现在103项研究(42.39%)中。开源LLM在85项研究(34.98%)中使用，两者结合使用的有55项研究(22.63%)。专有LLM主要来自OpenAI的GPT系列，开源LLM主要包括DeepSeek、Gemma、LLaMA和Qwen系列。",
    ),

    # ── 2. ClinicalAgent ────────────────────────────────────────────────────
    EvalCase3(
        case_id="D3-CLIN-01",
        doc_source="2_ClinicalAgent_MultiAgent_ClinicalTrial",
        question="ClinicalAgent在临床试验结果预测中取得的PR-AUC分数是多少？",
        ground_truth="ClinicalAgent在临床试验结果预测中取得了0.7908的PR-AUC，相比标准提示方法(standard prompt method)提高了0.3326。",
    ),
    EvalCase3(
        case_id="D3-CLIN-02",
        doc_source="2_ClinicalAgent_MultiAgent_ClinicalTrial",
        question="ClinicalAgent框架中的Planning Agent使用了什么推理方法来分解问题？",
        ground_truth="Planning Agent使用LEAST-TO-MOST推理方法，系统地将复杂问题分解为更小、更易管理的子问题。这种逐步分解有助于有针对性的干预，每个子问题由最合适的专家智能体处理。",
    ),
    EvalCase3(
        case_id="D3-CLIN-03",
        doc_source="2_ClinicalAgent_MultiAgent_ClinicalTrial",
        question="ClinicalAgent的Efficacy Agent使用了哪些外部数据源来评估药物疗效？",
        ground_truth="Efficacy Agent使用DrugBank数据库和HetioNet知识图谱。DrugBank提供详细的药物数据，包括化学、药理和药学信息。HetioNet是一个综合性生物网络，涵盖超过47,000个不同类型的节点和超过200万个关系，用于追踪和可视化药物与疾病之间的通路。",
    ),

    # ── 3. Prompt-to-Pill ───────────────────────────────────────────────────
    EvalCase3(
        case_id="D3-PTP-01",
        doc_source="3_Prompt_to_Pill_MultiAgent_DrugDiscovery",
        question="Prompt-to-Pill架构由哪个核心组件负责协调预临床和临床两个阶段？",
        ground_truth="Prompt-to-Pill架构由中央Orchestrator负责协调，预临床阶段和临床阶段都由这一核心组件统筹。",
    ),
    EvalCase3(
        case_id="D3-PTP-02",
        doc_source="3_Prompt_to_Pill_MultiAgent_DrugDiscovery",
        question="Prompt-to-Pill系统综述了多少篇LLM相关研究？覆盖了哪些年份？",
        ground_truth="该系统综述了51篇发表于2022年至2025年的出版物，研究活动在2024年达到高峰(14篇临床前研究、9篇临床研究)，2025年有16篇研究，2022年有4篇，2023年有8篇。",
    ),
    EvalCase3(
        case_id="D3-PTP-03",
        doc_source="3_Prompt_to_Pill_MultiAgent_DrugDiscovery",
        question="Prompt-to-Pill的Patient-Matching Agent使用什么模型来评估患者EHR描述？",
        ground_truth="Patient-Matching Agent使用Panacea模型来评估患者EHR描述，并识别符合试验纳入和排除标准的候选者。",
    ),

    # ── 4. ai-06-00226 (RAG in Healthcare Comprehensive Review) ─────────────
    EvalCase3(
        case_id="D3-AI06-01",
        doc_source="ai-06-00226",
        question="该RAG医疗综述聚焦于临床领域中的哪三类主要应用？",
        ground_truth="该综述聚焦于RAG在临床领域中的三类主要应用：诊断支持、电子健康记录(EHR)摘要和医学问答。",
    ),
    EvalCase3(
        case_id="D3-AI06-02",
        doc_source="ai-06-00226",
        question="RAG有哪三种主要架构变体？",
        ground_truth="RAG有三种主要架构变体：1) Naïve RAG，使用固定的不可训练的检索器和冻结的LLM，简单但存在检索不相关内容的问题；2) Advanced RAG，通过预检索、检索和后检索三阶段管线增强，包含查询重写、重排序和过滤；3) Modular RAG，将架构分解为可独立配置的模块，支持细粒度控制和可扩展性。",
    ),
    EvalCase3(
        case_id="D3-AI06-03",
        doc_source="ai-06-00226",
        question="该综述初始检索得到多少条记录？去重后剩多少条？",
        ground_truth="该综述初始检索得到123条记录，去重46条后剩余77条进入标题和摘要筛选。",
    ),

    # ── 5. AI Pharmacovigilance Drug Safety ──────────────────────────────────
    EvalCase3(
        case_id="D3-AIPV-01",
        doc_source="5_AI_Pharmacovigilance_DrugSafety",
        question="老年患者(60岁以上)住院期间发生药物不良反应(ADR)的比例是多少？",
        ground_truth="60岁以上的老年人群中，有15%-35%在住院期间会经历药物不良反应(ADR)，估计每年的管理成本为301亿美元。",
    ),
    EvalCase3(
        case_id="D3-AIPV-02",
        doc_source="5_AI_Pharmacovigilance_DrugSafety",
        question="FDA的Sentinel系统自全面实施以来完成了多少次安全性分析？",
        ground_truth="FDA的Sentinel系统自全面实施以来已进行了超过250次安全性分析。该系统包括主动风险识别和分析(Active Risk Identification and Analysis)组件，能够利用真实世界数据以前所未有的速度和效率评估上市后安全性信号。",
    ),
    EvalCase3(
        case_id="D3-AIPV-03",
        doc_source="5_AI_Pharmacovigilance_DrugSafety",
        question="WHO全球ICSR数据库由哪个机构管理？该数据库名称是什么？",
        ground_truth="WHO全球ICSR数据库由乌普萨拉监测中心(Uppsala Monitoring Centre, UMC)管理，数据库名称是VigiBase。",
    ),

    # ── 6. ICH E6(R3) GCP 2025 ─────────────────────────────────────────────
    EvalCase3(
        case_id="D3-ICH-01",
        doc_source="6_ICH_E6R3_GCP_2025",
        question="ICH E6(R3) GCP指南是什么时候在Step 4最终通过的？",
        ground_truth="ICH E6(R3)于2025年1月6日在Step 4获得ICH大会监管成员的最终通过(Endorsement by the Regulatory Members of the ICH Assembly under Step 4)。",
    ),
    EvalCase3(
        case_id="D3-ICH-02",
        doc_source="6_ICH_E6R3_GCP_2025",
        question="ICH E6(R3)中，Quality of a clinical trial is considered as 什么？",
        ground_truth="Quality of a clinical trial is considered in this guideline as fitness for purpose.",
    ),
    EvalCase3(
        case_id="D3-ICH-03",
        doc_source="6_ICH_E6R3_GCP_2025",
        question="ICH E6(R3)中关于知情同意的第2项原则有哪些核心要求？",
        ground_truth="第2项原则要求知情同意是试验伦理实施的一个核心特征，临床试验参与应是自愿的，基于确保参与者充分知情的同意过程。应在参与前获得并记录自由给予的知情同意。无法提供知情同意的参与者应由其法定代理人代为同意。信息和过程应使参与者能够评估参与试验的获益、风险和负担。",
    ),

    # ── 7. NMPA GCP 2020 ───────────────────────────────────────────────────
    EvalCase3(
        case_id="D3-NMPA-01",
        doc_source="7_NMPA_GCP_2020_第57号",
        question="根据NMPA GCP 2020，严重不良事件(SAE)的定义包括哪些情况？",
        ground_truth="严重不良事件指受试者接受试验用药品后出现死亡、危及生命、永久或者严重的残疾或者功能丧失、受试者需要住院治疗或者延长住院时间，以及先天性异常或者出生缺陷等不良医学事件。",
    ),
    EvalCase3(
        case_id="D3-NMPA-02",
        doc_source="7_NMPA_GCP_2020_第57号",
        question="NMPA GCP 2020中，伦理委员会的审查意见有哪些？",
        ground_truth="伦理委员会的审查意见有：同意；必要的修改后同意；不同意；终止或者暂停已同意的研究。",
    ),
    EvalCase3(
        case_id="D3-NMPA-03",
        doc_source="7_NMPA_GCP_2020_第57号",
        question="NMPA GCP 2020中，研究者和临床试验机构需要具备哪些资格要求？",
        ground_truth="根据第十六条，研究者和临床试验机构应当具备的资格包括：(一)具有在临床试验机构的执业资格，具备临床试验所需的专业知识、培训经历和能力；(二)熟悉申办者提供的试验方案、研究者手册、试验药物相关资料信息；(三)熟悉并遵守本规范和临床试验相关的法律法规；(四)保存一份由研究者签署的职责分工授权表；(五)接受申办者组织的监查和稽查，以及药品监督管理部门的检查。",
    ),

    # ── 8. GCP 常见问题 FAQ ──────────────────────────────────────────────────
    EvalCase3(
        case_id="D3-GCPF-01",
        doc_source="8_GCP常见问题FAQ",
        question="根据GCP FAQ，ALCOA+原则中各字母分别代表什么含义？",
        ground_truth="ALCOA+是临床试验数据质量的核心原则：A(Attributable，可归因)指数据可追溯到采集者；L(Legible，清晰可读)指数据易读且永久保存；C(Contemporaneous，同步性)指数据在观察时即时记录；O(Original，原始性)指保留原始记录；A(Accurate，准确性)指数据真实、正确、完整。"+"包括完整性(Complete)、一致性(Consistent)、持久性(Enduring)和可用性(Available)。",
    ),
    EvalCase3(
        case_id="D3-GCPF-02",
        doc_source="8_GCP常见问题FAQ",
        question="GCP中稽查(Audit)和检查(Inspection)有什么区别？",
        ground_truth="稽查由申办者的独立稽查部门执行，是内部质量保证活动，通常提前通知，目的是评估质量体系合规性，结果提交申办者管理层。检查由监管机构(NMPA/FDA/EMA)执行，是官方监管行为，可能事先通知或不通知，目的是评估数据可靠性和受试者保护，结果可能影响审批决策。",
    ),
    EvalCase3(
        case_id="D3-GCPF-03",
        doc_source="8_GCP常见问题FAQ",
        question="ICH E6(R3) 2025版有哪些重要更新？",
        ground_truth="ICH E6(R3) 2025版主要更新包括：引入质量源于设计(QbD)理念，鼓励基于风险的方法；强化电子源数据、电子签名和计算机化系统的要求(数字化与电子系统)；允许远程知情同意、远程访视等去中心化临床试验(DCT)新模式；适用范围扩大，涵盖更广泛的临床试验类型包括真实世界研究；要求监查、记录等活动的复杂程度与试验风险相匹配(proportionality原则)。",
    ),

    # ── 9. 药品不良反应与药物警戒 FAQ ─────────────────────────────────────────
    EvalCase3(
        case_id="D3-PVF-01",
        doc_source="9_药品不良反应与药物警戒FAQ",
        question="AE、ADR、SAE、SUSAR这四个术语的定义和关键区别是什么？",
        ground_truth="AE(不良事件)指受试者接受试验药品后出现的所有不良医学事件，不一定与药品有因果关系。ADR(药品不良反应)指合格药品在正常用法用量下出现的与用药目的无关的有害反应。SAE(严重不良事件)指导致死亡、危及生命、需住院、致残等严重后果的不良事件。SUSAR(可疑非预期严重不良反应)指严重的、非预期的、与药品可能有关的反应。关键区别：AE强调时间关联性，ADR强调因果关系，SAE强调严重程度，SUSAR同时满足严重、非预期和可疑因果关系。",
    ),
    EvalCase3(
        case_id="D3-PVF-02",
        doc_source="9_药品不良反应与药物警戒FAQ",
        question="个体病例安全报告(ICSR)必须包含哪四个最小信息要素？",
        ground_truth="一份有效的ICSR必须包含以下四个要素：1) 可识别的患者（至少一个患者标识信息如首字母缩写、年龄、性别等）；2) 可识别的报告者（至少一个报告人联系方式）；3) 可疑药品（药品名称，通用名或商品名）；4) 不良事件（对不良反应的描述）。",
    ),
    EvalCase3(
        case_id="D3-PVF-03",
        doc_source="9_药品不良反应与药物警戒FAQ",
        question="WHO-UMC因果关系评估系统将药物不良反应的因果关系分为哪几个类别？",
        ground_truth="WHO-UMC因果关系评估系统是全球最常用的方法，将因果关系分为六个类别：1) 肯定(Certain)：时间关系合理、不能用疾病或药物解释、撤药后改善、再次用药再现；2) 很可能(Probable)：时间关系合理、撤药后改善、不能用疾病解释；3) 可能(Possible)：时间关系合理、可用疾病或其他药物解释；4) 不太可能(Unlikely)：时间关系不合理、可用其他因素解释；5) 无法评价(Conditional)：事件报告不充分需补充信息；6) 无法评价(Unassessable)：信息矛盾或不可靠。",
    ),
]

ALL_MED_CASES_V3 = MED_CASES_V3
