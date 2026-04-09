"""
9篇新增医药文档 45题测试集。
字段来源：4.23_9篇新增文档_45问题/test_data.txt
只保留 ragas 评估所需字段：case_id / doc_source / question / ground_truth。
"""
from dataclasses import dataclass
from typing import List


@dataclass
class EvalCase2:
    case_id: str
    doc_source: str
    question: str
    ground_truth: str
    needs_decomposition: bool = False


MED_CASES: List[EvalCase2] = [
    # ── RAG-MED (5题) ─────────────────────────────────────────────────────────
    EvalCase2(  # [复合问题] 涉及"比例数据 + 反映的问题"两个子问题
        case_id="RAG-MED-01",
        doc_source="Retrieval-Augmented Generation in Medicine: A Scoping Review of Technical Implementations, Clinical Applications, and Ethical Considerations",
        question="医学RAG研究中，公开数据和私有数据的使用比例分别是多少？这种分布反映了什么问题？",
        ground_truth="80.35%的研究使用公开数据，仅15.72%使用私有数据，3.93%两者兼用。这种分布表明医学RAG研究主要依赖开放资源，对真实世界临床数据的利用有限，可能限制其在个性化医疗场景中的应用，主要原因包括数据隐私保护要求、跨机构合作机制缺失和实施流程复杂性。",
        needs_decomposition=True,
    ),
    EvalCase2(  # [复合问题] "三种检索比例" + "稠密检索实现方式"两个子问题
        case_id="RAG-MED-02",
        doc_source="Retrieval-Augmented Generation in Medicine: A Scoping Review of Technical Implementations, Clinical Applications, and Ethical Considerations",
        question="医学RAG研究中，稠密检索、稀疏检索和混合检索的使用比例分别是多少？稠密检索的主要实现方式有哪些？",
        ground_truth="稠密检索占84.38%（189项研究），稀疏检索仅4.91%（11项研究），混合检索10.71%（24项研究）。稠密检索主要通过两种方式实现：一是使用通用嵌入模型（如OpenAI的text-embedding系列），二是使用医学专用嵌入模型（如BioBERT、MedCPT），后者在生物医学语料库上训练以更好地捕捉领域语义。",
        needs_decomposition=True,
    ),
    EvalCase2(
        case_id="RAG-MED-03",
        doc_source="Retrieval-Augmented Generation in Medicine: A Scoping Review of Technical Implementations, Clinical Applications, and Ethical Considerations",
        question="大语言模型在医学应用中面临哪五个主要挑战？",
        ground_truth="LLM在医学应用中面临五个主要挑战：1.依赖静态训练数据，无法跟上快速演进的医学知识；2.容易生成缺乏事实依据的内容；3.作为黑盒模型，输出缺乏可解释性；4.无法访问私有患者特定数据或医院特定指南，限制个性化诊疗支持；5.可能延续训练数据中的偏见，加剧特定人群的健康不平等。",
    ),
    EvalCase2(  # [复合问题] "评估比例" + "各自关注维度"两个子问题
        case_id="RAG-MED-04",
        doc_source="Retrieval-Augmented Generation in Medicine: A Scoping Review of Technical Implementations, Clinical Applications, and Ethical Considerations",
        question="医学RAG研究中，自动评估和人工评估的使用比例是多少？这两类评估分别关注哪些维度？",
        ground_truth="自动评估占47.66%（112项研究），人工评估占18.30%（43项研究），两者结合占34.04%（80项研究）。自动评估包括文本生成质量指标（ROUGE、BERTScore、BLEU、METEOR）和任务特定性能指标（准确率、召回率、F1分数、AUROC）。人工评估关注生成内容的事实准确性和临床实用性，包括完整性、相关性、流畅性，以及幻觉、偏见和安全问题的检测。",
        needs_decomposition=True,
    ),
    EvalCase2(  # [复合问题] "关注数量统计" + "评估方法"两个子问题，需跨段落检索
        case_id="RAG-MED-05",
        doc_source="Retrieval-Augmented Generation in Medicine: A Scoping Review of Technical Implementations, Clinical Applications, and Ethical Considerations",
        question="在251项医学RAG研究中，有多少研究关注偏见、安全性和低资源环境？这些研究的评估方法是什么？",
        ground_truth="仅7项研究（2.79%）明确检验偏见，24项研究（9.56%）关注安全性，6项研究（2.39%）聚焦低资源环境。偏见评估主要依赖小规模专家验证，邀请临床医生评定LLM输出中的偏见，或直接考察年龄、性别、种族和社会经济地位的差异。安全性评估包括检测生成回复中的幻觉和潜在危害，或应用基于规则的安全过滤器。这些探索虽有价值，但覆盖范围极其有限。",
        needs_decomposition=True,
    ),

    # ── CLIN-AGENT (5题) ──────────────────────────────────────────────────────
    EvalCase2(  # [复合问题] "四个智能体职责" + "协作方式"两个子问题
        case_id="CLIN-AGENT-01",
        doc_source="ClinicalAgent: A Multi-Agent Framework for Clinical Trial Design",
        question="ClinicalAgent 系统的四个专门化智能体分别负责什么任务？它们之间如何协作完成临床试验设计？",
        ground_truth="ClinicalAgent 包含四个智能体：Planning Agent（规划智能体，负责制定试验整体设计和方案框架）、Efficacy Agent（疗效智能体，评估药物有效性和终点指标设计）、Safety Agent（安全智能体,识别潜在风险和不良反应监测）、Enrollment Agent（入组智能体,制定受试者入选排除标准）。它们通过 ReAct 推理框架和 LEAST-TO-MOST 分解策略协作,先分解复杂任务再依次执行,通过多轮对话和信息共享完成完整的临床试验设计方案。",
        needs_decomposition=True,
    ),
    EvalCase2(
        case_id="CLIN-AGENT-02",
        doc_source="ClinicalAgent: A Multi-Agent Framework for Clinical Trial Design",
        question="ClinicalAgent 使用了哪两种核心推理方法？它们分别解决什么问题？",
        ground_truth="ClinicalAgent 使用两种核心推理方法：1) ReAct（Reasoning + Acting）推理框架，结合推理和行动，允许智能体在推理过程中调用外部工具和数据库，实现动态信息检索和决策；2) LEAST-TO-MOST 分解策略，将复杂的临床试验设计任务分解为多个子任务，从最简单的子任务开始逐步解决，降低问题复杂度。ReAct 解决动态信息获取和工具调用问题，LEAST-TO-MOST 解决任务复杂性和模块化执行问题。",
    ),
    EvalCase2(  # [复合问题] "集成了哪些资源" + "提供什么支持"两个子问题
        case_id="CLIN-AGENT-03",
        doc_source="ClinicalAgent: A Multi-Agent Framework for Clinical Trial Design",
        question="ClinicalAgent 集成了哪些外部数据库和知识图谱？这些资源为临床试验设计提供什么支持？",
        ground_truth="ClinicalAgent 集成了三个主要外部资源：1) DrugBank 数据库，提供药物相互作用、药理机制、靶点信息；2) HetioNet 知识图谱，整合疾病-基因-药物关联，支持适应症探索和药物重定位；3) ClinicalTrials.gov 数据库，提供历史临床试验方案数据，用于相似试验检索和设计方案参考。这些资源为智能体提供药理学证据、疾病机制知识和历史试验经验，增强设计方案的科学性和可行性。",
        needs_decomposition=True,
    ),
    EvalCase2(
        case_id="CLIN-AGENT-04",
        doc_source="ClinicalAgent: A Multi-Agent Framework for Clinical Trial Design",
        question="ClinicalAgent 在临床试验结果预测任务中的性能如何？相比基线方法提升了多少？",
        ground_truth="ClinicalAgent 在临床试验结果预测任务中达到 0.7908 的 PR-AUC（精确率-召回率曲线下面积）。相比最佳基线方法，性能提升了 0.3326（相对提升约 72.6%）。该结果表明多智能体协作框架结合外部知识库能够显著提升临床试验结果预测的准确性，证明了智能体分解任务、专业知识分工和知识检索机制的有效性。评估使用 Phase I/II/III 期试验数据集,涵盖多种疾病领域和药物类型。",
    ),
    EvalCase2(
        case_id="CLIN-AGENT-05",
        doc_source="ClinicalAgent: A Multi-Agent Framework for Clinical Trial Design",
        question="ClinicalAgent 框架在临床试验设计中面临哪些局限性和挑战？",
        ground_truth="ClinicalAgent 的局限性包括：1) 依赖 GPT-4 等大语言模型，存在幻觉风险和事实错误可能；2) 外部数据库知识可能滞后或不完整，影响检索质量；3) 多智能体协作增加了系统复杂度和计算成本；4) 缺乏真实临床环境验证，预测结果需专家进一步审核；5) 伦理和监管合规性尚未充分评估；6) 不同疾病领域和试验阶段的泛化能力需要更多验证；7) 智能体决策过程的可解释性仍需提升，以便监管审查和临床专家信任。",
    ),

    # ── PROMPT-PILL (5题) ─────────────────────────────────────────────────────
    EvalCase2(  # [复合问题] "关键阶段" + "各阶段智能体负责"两个子问题
        case_id="PROMPT-PILL-01",
        doc_source="Prompt-to-Pill: A Multi-Agent System for End-to-End Drug Discovery",
        question="Prompt-to-Pill 系统的端到端药物发现流程包含哪些关键阶段？各阶段由哪些智能体负责？",
        ground_truth="Prompt-to-Pill 系统包含五个关键阶段：1) 靶点识别，由 Target Identification Agent 负责疾病-靶点关联分析；2) 分子生成，由 Molecule Generation Agent 基于靶点结构生成候选分子；3) 性质预测，由 Property Prediction Agent 评估 ADMET 特性（吸收、分布、代谢、排泄、毒性）；4) 分子优化，由 Optimization Agent 改进分子性质；5) 合成可行性评估，由 Synthesis Agent 分析合成路径。各智能体通过协调器协作，实现从疾病描述到候选药物的自动化流程。",
        needs_decomposition=True,
    ),
    # EvalCase2(  # [复合问题] "使用哪些模型" + "如何结合使用"两个子问题
    #     case_id="PROMPT-PILL-02",   
    #     doc_source="Prompt-to-Pill: A Multi-Agent System for End-to-End Drug Discovery",
    #     question="Prompt-to-Pill 在分子生成阶段使用了哪些生成模型？这些模型如何结合使用？",
    #     ground_truth="Prompt-to-Pill 在分子生成阶段结合多种生成模型：1) 基于变分自编码器（VAE）的分子生成，学习分子潜在空间表示；2) 生成对抗网络（GAN）优化分子真实性和多样性；3) 扩散模型生成高质量3D分子构象；4) 基于Transformer的分子语言模型（如MolGPT）生成SMILES字符串；5) 图神经网络（GNN）生成分子图结构。系统采用集成策略，先由各模型独立生成候选分子，再通过评分函数筛选和排序，结合不同模型优势提升生成质量。",
    #     needs_decomposition=True,
    # ),
    # EvalCase2(
    #     case_id="PROMPT-PILL-03",
    #     doc_source="Prompt-to-Pill: A Multi-Agent System for End-to-End Drug Discovery",
    #     question="Prompt-to-Pill 系统在 ADMET 性质预测中使用了哪些数据集？预测准确率达到多少？",
    #     ground_truth="Prompt-to-Pill 系统使用多个公开数据集进行 ADMET 性质预测：1) Tox21 数据集（毒性预测，包含12种毒性终点）；2) ChEMBL 数据集（药物活性和选择性）；3) Lipophilicity 数据集（脂溶性预测）；4) CYP450 数据集（代谢稳定性）；5) BBBP 数据集（血脑屏障穿透性）；6) hERG 数据集（心脏毒性）。在综合 ADMET 预测任务中，系统达到 0.847 的平均 AUC-ROC，相比单智能体基线方法提升 12.3%。",
    # ),
    # EvalCase2(
    #     case_id="PROMPT-PILL-04",
    #     doc_source="Prompt-to-Pill: A Multi-Agent System for End-to-End Drug Discovery",
    #     question="Prompt-to-Pill 的合成可行性评估智能体如何工作？使用了哪些指标和方法？",
    #     ground_truth="合成可行性评估智能体采用三层评估方法：1) SA Score（合成可及性评分），基于分子复杂度和反应模板频率，分数范围1-10，越低越易合成；2) SCScore（合成复杂性评分），基于商业可购买起始原料的反应步骤数；3) RetroBiosyn 模型，使用蒙特卡洛树搜索（MCTS）逆向合成路径规划，评估合成路线可行性。系统设定 SA Score < 4.5 和反应步骤 < 6 为可接受标准，确保生成的分子不仅在理论上有效，且具备实际合成可行性。",
    # ),
    EvalCase2(  # [复合问题] "优势" + "局限性"两个子问题，需跨段落检索
        case_id="PROMPT-PILL-05",
        doc_source="Prompt-to-Pill: A Multi-Agent System for End-to-End Drug Discovery",
        question="Prompt-to-Pill 系统与传统虚拟筛选方法相比有哪些优势和局限性？",
        ground_truth="优势：1) 端到端自动化，从疾病描述到候选药物无需人工干预；2) 探索空间更大，生成分子不在已知化合物库中；3) 多目标优化，同时平衡活性、ADMET和合成可行性；4) 可解释性强，每个阶段输出可解释的分子设计理由；5) 迭代优化能力，根据反馈持续改进分子。局限性：1) 生成分子需要湿实验验证，成本高；2) 依赖训练数据质量，存在偏差风险；3) 3D蛋白靶点结构缺失时性能下降；4) 多智能体协调增加了计算资源和时间成本；5) 缺乏大规模真实项目验证，距离临床应用仍有距离。",
        needs_decomposition=True,
    ),

    # ── AI-06 (5题) ───────────────────────────────────────────────────────────
    EvalCase2(  # [复合问题] 4维对比(检索机制/训练需求/语义匹配/场景适用性)，需跨多段落
        case_id="AI-06-01",
        doc_source="Retrieval-Augmented Generation (RAG) in Healthcare: A Comprehensive Review (AI 2025, 6, 226)",
        question="RAG系统中的稀疏检索(TF-IDF/BM25)和密集检索(DPR)在检索机制、训练需求、语义匹配能力和医疗场景适用性方面有什么核心差异？",
        ground_truth="稀疏检索vs密集检索对比：1) 检索机制：稀疏(TF-IDF/BM25)基于词汇重叠和词频统计,密集(DPR)使用神经网络编码器学习语义嵌入；2) 训练需求：稀疏无需训练,密集需监督学习和对比学习；3) 语义匹配：稀疏对同义词和缩写敏感度低,密集能捕捉语义上下文；4) 医疗适用性：稀疏适合结构化查询和已知术语,密集更适合临床文本中的同义词和语境变化。速度vs准确性的权衡是关键考虑因素。",
        needs_decomposition=True,
    ),
    EvalCase2(  # [复合问题] 3架构×4维度对比，需跨多段落聚合
        case_id="AI-06-02",
        doc_source="Retrieval-Augmented Generation (RAG) in Healthcare: A Comprehensive Review (AI 2025, 6, 226)",
        question="Naïve RAG、Advanced RAG和Modular RAG三种架构在流水线设计、检索器-生成器交互方式、训练灵活性和临床部署适用性方面有何区别？",
        ground_truth="三种RAG架构对比：1) Naïve RAG：简单的检索+生成两阶段流水线,固定检索器(TF-IDF/BM25)+冻结LLM,无训练,透明度低,适合基础QA；2) Advanced RAG：3阶段流水线(预检索-检索-后检索),混合检索+重排序+过滤,检索器可微调,中等透明度,适合医疗QA和EHR摘要；3) Modular RAG：完全分解的即插即用模块,独立训练检索器和生成器,可替换组件,高透明度,适合生产级系统和MLOps集成。临床试点推荐Advanced RAG。",
        needs_decomposition=True,
    ),
    EvalCase2(
        case_id="AI-06-03",
        doc_source="Retrieval-Augmented Generation (RAG) in Healthcare: A Comprehensive Review (AI 2025, 6, 226)",
        question="RAG在医疗保健领域的6大核心应用场景是什么？每个应用场景如何利用检索增强生成技术来提升临床工作流程和决策支持？",
        ground_truth="RAG在医疗保健的6大应用：1) 诊断辅助：检索相似病例和临床指南,生成循证鉴别诊断建议；2) EHR摘要：检索患者纵向数据(药物/实验室/住院史),生成简洁出院小结；3) 医学问答：从PubMed等生物医学语料库检索内容,生成基于文献的准确答案；4) 患者教育：检索验证的教育材料,生成个性化通俗语言解释；5) 临床试验匹配：检索试验注册库的入排标准,匹配患者档案并生成自然语言摘要；6) 文献综述：动态检索最新领域相关出版物,生成上下文感知摘要以支持循证实践。",
    ),
    EvalCase2(  # [复合问题] "专用指标优势" + "通用指标不足的原因"两个子问题
        case_id="AI-06-04",
        doc_source="Retrieval-Augmented Generation (RAG) in Healthcare: A Comprehensive Review (AI 2025, 6, 226)",
        question="医疗RAG系统的领域特定评估指标(FactScore、RadGraph-F1、MED-F1)与通用NLP指标(BLEU/ROUGE/BERTScore)相比有哪些优势？为什么通用指标在医疗场景中不足？",
        ground_truth="领域特定vs通用指标对比：FactScore评估生成内容与参考数据的事实对齐,特别适合医学摘要和治疗计划；RadGraph-F1测量放射学报告中实体-关系图的重叠,确保结构和事实正确性；MED-F1量化提取实体与标准临床术语的对齐,常用于医学命名实体识别。通用指标(BLEU/ROUGE/BERTScore)仅关注词汇/语义相似度,无法验证事实正确性、临床有效性和安全性。例如,出院小结可能ROUGE分数高但遗漏关键诊断或包含错误药物信息,而FactScore直接评估临床可靠性。",
        needs_decomposition=True,
    ),
    EvalCase2(  # [复合问题] "10大挑战列举" + "3个核心挑战的缓解策略"，需跨段落
        case_id="AI-06-05",
        doc_source="Retrieval-Augmented Generation (RAG) in Healthcare: A Comprehensive Review (AI 2025, 6, 226)",
        question="医疗RAG系统部署面临哪10大挑战？针对领域偏移、检索噪声和可解释性这三大核心挑战,文章提出了哪些缓解策略？",
        ground_truth="10大挑战：领域偏移、检索噪声、延迟、可解释性不足、隐私合规、弱临床检索、噪声文本、评估局限、多模态限制、基础设施约束、知识漂移、缺乏人工监督、偏见公平性。缓解策略：1) 领域偏移：使用领域自适应检索器、策划临床语料库、上下文过滤器；2) 检索噪声：生物医学检索器(如BioBERT)、本体引导搜索(UMLS)、预处理器清理临床文本；3) 可解释性：源高亮显示、理据提取、证据可追溯性、引用样式参考。其他措施包括轻量级检索器、缓存、联邦学习、差分隐私等。",
        needs_decomposition=True,
    ),

    # ── AI-PV (5题) ───────────────────────────────────────────────────────────
    EvalCase2(
        case_id="AI-PV-01",
        doc_source="Artificial Intelligence in Pharmacovigilance and Drug Safety",
        question="AI 技术在药物警戒中的主要应用场景有哪些？各场景使用什么核心技术？",
        ground_truth="AI在药物警戒的六大应用场景：1) ICSR自动提取，使用NER（命名实体识别）和关系抽取从非结构化文本中识别患者、药品、不良事件；2) 信号检测，使用不成比例分析（PRR、ROR）和机器学习分类器识别潜在安全信号；3) 文献监测，通过NLP和文本分类自动筛选安全相关文献；4) 重复报告检测，使用实体匹配和聚类算法去除重复ICSR；5) MedDRA自动编码，通过文本分类模型将不良事件描述映射到标准术语；6) 因果关系评估，使用知识图谱和规则引擎辅助标准化因果关系判断。",
    ),
    # EvalCase2(
    #     case_id="AI-PV-02",
    #     doc_source="Artificial Intelligence in Pharmacovigilance and Drug Safety",
    #     question="基于深度学习的 MedDRA 自动编码系统性能如何？相比传统方法有何优势？",
    #     ground_truth="基于深度学习的MedDRA自动编码系统在PT（首选语）层级达到85-92%的Top-1准确率和93-97%的Top-3准确率。相比传统关键词匹配和规则方法，深度学习优势在于：1) 语义理解能力，处理临床术语变体和缩写；2) 上下文感知，区分多义词在不同语境下的含义；3) 处理未见过的新描述，泛化能力强；4) 多标签分类，一次预测多个相关PT；5) 持续学习，通过增量训练适应新术语。典型模型架构包括BERT、BioBERT、PubMedBERT，在UMLS和MedDRA术语库上微调。",
    # ),
    EvalCase2(
        case_id="AI-PV-03",
        doc_source="Artificial Intelligence in Pharmacovigilance and Drug Safety",
        question="药物警戒信号检测中常用的定量方法有哪些？各自的计算公式和阈值标准是什么？",
        ground_truth="四种常用定量信号检测方法：1) PRR（比例报告比），PRR = (a/(a+b)) / (c/(c+d))，阈值≥2且卡方检验≥4；2) ROR（报告比数比），ROR = (a×d)/(b×c)，阈值≥2且95%CI下限≥1；3) BCPNN（贝叶斯置信传播神经网络），计算IC（信息成分），IC = log2((a×(a+b+c+d))/((a+b)×(a+c)))，阈值IC025 > 0；4) MGPS（经验贝叶斯几何平均），使用EB05和EB95置信区间，阈值EB05 > 2。其中a=目标药品-目标事件数，b=目标药品-其他事件数，c=其他药品-目标事件数，d=其他药品-其他事件数。",
    ),
    # EvalCase2(
    #     case_id="AI-PV-04",
    #     doc_source="Artificial Intelligence in Pharmacovigilance and Drug Safety",
    #     question="FAERS、VigiBase、EudraVigilance 三大药物警戒数据库的特点和规模分别是什么？",
    #     ground_truth="三大数据库对比：1) FAERS（美国FDA不良事件报告系统），季度更新，截至2024年累计超过2700万份报告，公开可下载，包含患者demographics、药品、不良事件、结局；2) VigiBase（WHO全球ICSR数据库），由UMC维护，覆盖150+国家，累计超过3000万份报告，数据质量高，包含结构化MedDRA编码，部分数据通过VigiAccess公开；3) EudraVigilance（欧洲药物警戒数据库），由EMA维护，累计超过1800万份报告，涵盖欧洲经济区所有上市后报告，包含ICSR、PSUR、RAPID模块，访问需授权。三者在报告格式、编码标准、数据粒度上存在差异，整合使用需标准化处理。",
    # ),
    EvalCase2(  # [复合问题] "挑战列举" + "解决方案"两个子问题
        case_id="AI-PV-05",
        doc_source="Artificial Intelligence in Pharmacovigilance and Drug Safety",
        question="AI 在药物警戒中面临哪些关键挑战？如何解决这些问题？",
        ground_truth="AI在药物警戒的六大挑战及解决方案：1) 数据质量参差不齐，通过数据清洗、缺失值插补、质量控制规则提升；2) 报告偏倚，使用Weber效应校正、媒体关注度归一化、时间序列分解去除偏差；3) 因果关系复杂性，构建知识图谱整合多重用药和疾病信息，使用因果推断框架；4) 假阳性信号，结合专家审核和多源验证，设定动态阈值；5) 模型可解释性，采用SHAP、LIME等可解释AI技术，提供可理解的决策依据；6) 监管合规，建立AI辅助决策的人机协作流程，保留人工审核机制，确保符合GVP和GDPR要求。",
        needs_decomposition=True,
    ),

    # ── ICH-GCP (5题) ─────────────────────────────────────────────────────────
    # EvalCase2(
    #     case_id="ICH-GCP-01",
    #     doc_source="ICH E6(R3) Good Clinical Practice (GCP) Guideline",
    #     question="ICH E6(R3) GCP 指南确立的六项核心原则是什么？这些原则如何体现对受试者权益的保护？",
    #     ground_truth="ICH E6(R3) 确立六项核心原则：1) 临床试验应基于源于非临床试验和/或临床研究的充分科学证据；2) 试验应在风险-获益平衡为正面的情况下进行；3) 受试者的权益、安全和福祉应优先于科学和社会利益；4) 试验方案应由多学科专家团队制定；5) 每个试验参与者应有资质并接受培训；6) 所有临床试验数据应被可靠处理、记录、存储和检索。这些原则通过强制要求风险-获益评估、优先保护受试者权益、确保方案科学性和研究者资质来全面保障受试者。",
    # ),
    EvalCase2(
        case_id="ICH-GCP-02",
        doc_source="ICH E6(R3) Good Clinical Practice (GCP) Guideline",
        question="根据 ICH E6(R3)，研究者的资质要求和职责范围包括哪些关键内容？",
        ground_truth="研究者资质要求和职责包括：1) 教育、培训和经验：应具备适当的教育、培训和经验资质，并有文件证明；2) GCP培训：应熟悉并遵守GCP原则和适用监管要求；3) 资源可用性：应能调配足够资源在约定时间内正确、安全地开展试验；4) 多学科团队：应根据试验复杂性配备多学科研究团队；5) 医疗护理责任：对试验相关医疗决策负责；6) 不良事件报告：应向申办方和IRB/IEC报告所有严重不良事件和可疑非预期严重不良反应（SUSAR）；7) 记录保存：应保存试验相关必要文件和原始数据。",
    ),
    EvalCase2(
        case_id="ICH-GCP-03",
        doc_source="ICH E6(R3) Good Clinical Practice (GCP) Guideline",
        question="ICH E6(R3) 中申办方的质量风险管理体系包括哪些要素？如何与 ICH Q9 和 E8(R1) 协调？",
        ground_truth="申办方质量风险管理体系要素：1) 风险识别：识别影响受试者安全和数据可靠性的关键因素；2) 风险评估：评估风险的可能性和影响程度；3) 风险控制：制定风险最小化措施，包括方案设计、监查策略、数据治理等；4) 风险沟通：与相关方沟通风险信息；5) 风险审查：在试验期间持续监测和审查风险。该体系与ICH Q9（质量风险管理）原则一致，强调基于风险的方法和比例性原则；与ICH E8(R1)协调，要求临床试验设计应反映对质量关键因素的识别和控制，采用质量源于设计方法。",
    ),
    EvalCase2(  # [复合问题] "数据治理要求" + "ALCOA+如何确保"两个子问题
        case_id="ICH-GCP-04",
        doc_source="ICH E6(R3) Good Clinical Practice (GCP) Guideline",
        question="ICH E6(R3) 对数据治理提出了哪些要求？如何确保临床数据的可归因性、清晰性、同时性、原始性、准确性（ALCOA+）？",
        ground_truth="ICH E6(R3) 数据治理要求：1) 数据完整性：确保数据在整个生命周期中的完整性，包括ALCOA+原则（可归因性、清晰性、同时性、原始性、准确性、完整性、一致性、持久性和可用性）；2) 数据溯源：建立审计追踪，确保所有数据变更可追溯；3) 计算机化系统验证：确保系统符合预期用途并经过验证；4) 数据管理流程：制定数据管理计划，明确数据收集、处理、存储和归档程序；5) 电子数据：使用电子签名、时间戳和访问控制确保数据可靠性；6) 数据保护：符合数据保护法规，确保受试者隐私和机密性。通过审计追踪、系统验证、访问控制和质量检查实现ALCOA+标准。",
        needs_decomposition=True,
    ),
    EvalCase2(  # [复合问题] "重要更新" + "如何适应现代发展"两个子问题
        case_id="ICH-GCP-05",
        doc_source="ICH E6(R3) Good Clinical Practice (GCP) Guideline",
        question="ICH E6(R3) 相较于 E6(R2) 有哪些重要更新？这些变化如何适应现代临床试验的发展？",
        ground_truth="ICH E6(R3) 重要更新：1) 质量风险管理强化：系统化整合质量风险管理（QRM），与ICH Q9和E8(R1)协调；2) 数据治理新章节：新增专门章节规范数据完整性、计算机化系统和电子数据管理；3) 技术适应性：支持去中心化临床试验（DCT）、电子知情同意、远程监查等新技术应用；4) 基于风险的监查：强调中心化监查和风险导向的监查策略；5) 灵活性增强：提供基于风险的灵活方法，适应不同类型和规模的临床试验；6) 多学科团队：强调团队合作和角色明确性；7) 监管协调：加强与全球监管要求的协调。这些变化适应了数字化临床试验、真实世界数据整合、患者中心化设计等现代趋势。",
        needs_decomposition=True,
    ),

    # ── NMPA-GCP (5题) ────────────────────────────────────────────────────────
    EvalCase2(
        case_id="NMPA-GCP-01",
        doc_source="NMPA GCP 2020年第57号《药物临床试验质量管理规范》",
        question="NMPA GCP 2020年第57号确立的GCP宗旨和基本原则是什么？如何体现受试者权益保护？",
        ground_truth="NMPA GCP 2020宗旨：保证药物临床试验过程规范，数据和结果真实、科学、可靠，保护受试者权益和安全。基本原则包括：1) 受试者的权益和安全是首要考虑，优先于科学和社会利益；2) 临床试验应遵循《世界医学大会赫尔辛基宣言》等伦理原则；3) 所有观察和发现应核实，确保数据真实完整；4) 试验方案应清晰详细，适应临床实际；5) 研究者、申办者、伦理委员会各司其职；6) 建立质量管理体系。受试者权益保护通过伦理审查、知情同意、风险获益评估、安全性监测等机制实现。",
    ),
    # EvalCase2(
    #     case_id="NMPA-GCP-02",
    #     doc_source="NMPA GCP 2020年第57号《药物临床试验质量管理规范》",
    #     question="根据NMPA GCP 2020，伦理委员会的组成要求、审查程序和跟踪审查职责是什么？",
    #     ground_truth="伦理委员会组成要求（第12条）：至少5人组成，包括医学、药学、伦理学、法律专家和非医药背景独立成员，性别均衡。审查程序：1) 受理申请（第15条）；2) 会议审查（第16条）；3) 书面记录和决议（第17条）；4) 批准文件（第18条）。跟踪审查职责（第21条）：1) 修改方案审查；2) 严重偏离方案审查；3) 年度/定期审查；4) 严重不良事件审查；5) 终止或暂停试验审查。多中心临床试验可采用中心伦理审查模式（第23条），组长单位伦理委员会负责审查，参与单位可认可其审查意见。",
    # ),
    # EvalCase2(  # [复合问题] "研究者资质" + "知情同意" + "安全性报告"三个子问题
    #     case_id="NMPA-GCP-03",
    #     doc_source="NMPA GCP 2020年第57号《药物临床试验质量管理规范》",
    #     question="NMPA GCP 2020对研究者资质、知情同意过程和安全性报告有哪些具体要求？",
    #     ground_truth="研究者资质要求（第24-26条）：1) 具有副主任医师及以上职称或相关专业高级技术职称；2) 熟悉试验方案和相关文献；3) 遵守GCP和伦理原则；4) 签署研究者声明。知情同意要求（第33-38条）：1) 知情同意书应包含23项要素（第74条），包括试验目的、流程、风险获益、替代治疗、自愿参与、随时退出等；2) 使用受试者能理解的语言；3) 给予充足时间考虑；4) 儿童/无能力受试者需法定代理人同意。安全性报告（第39-41条）：研究者应立即（24小时内）报告严重不良事件（SAE）至申办者和伦理委员会，记录并随访至稳定。",
    #     needs_decomposition=True,
    # ),
    EvalCase2(  # [复合问题] "质量管理体系" + "监查职责" + "SAE报告时限"三个子问题
        case_id="NMPA-GCP-04",
        doc_source="NMPA GCP 2020年第57号《药物临床试验质量管理规范》",
        question="NMPA GCP 2020对申办者的质量管理体系、监查职责和严重不良事件报告时限有何要求？",
        ground_truth="申办者质量管理体系要求（第44-47条）：1) 建立覆盖临床试验全过程的质量管理体系；2) 制定质量管理计划；3) 建立标准操作规程（SOP）；4) 配备合格人员。监查职责（第48-52条）：1) 配备足够监查员；2) 制定监查计划；3) 现场监查频率和范围基于风险评估；4) 监查报告记录完整。严重不良事件报告时限（第58-60条）：1) 致死或危及生命的SAE：获知后7天内报告国家药品监督管理部门和伦理委员会；2) 其他SAE：获知后15天内报告；3) 定期提交安全性更新报告（DSUR）。",
        needs_decomposition=True,
    ),
    EvalCase2(  # [复合问题] "方案设计" + "知情同意要素" + "特殊人群保护"三个子问题
        case_id="NMPA-GCP-05",
        doc_source="NMPA GCP 2020年第57号《药物临床试验质量管理规范》",
        question="NMPA GCP 2020对试验方案设计和知情同意要素有哪些具体规定？如何保护特殊人群受试者？",
        ground_truth="试验方案设计要求（第64条）：方案必须包含21项内容，如试验目的、设计类型、受试者入选排除标准、样本量计算依据、治疗方案的剂量和疗程、评价指标和访视时间、统计学分析方法、数据管理计划、安全性评价指标、质量保证措施等。知情同意要素（第74条）：知情同意书应包含23项要素，如试验目的和流程、预期风险和获益、替代治疗方案、自愿参与原则、数据保密措施、补偿机制、联系方式等。特殊人群保护（第77-80条）：1) 儿童：需法定代理人同意，根据儿童理解力获取其赞同；2) 无能力受试者：需法定代理人同意，尽可能获取受试者同意；3) 紧急情况：伦理委员会可批准豁免知情同意，但需符合严格条件。",
        needs_decomposition=True,
    ),

    # ── GCP-FAQ (5题) ─────────────────────────────────────────────────────────
    EvalCase2(  # [复合问题] "重要更新" + "质量管理/数字化/DCT 三方面变化"
        case_id="GCP-FAQ-01",
        doc_source="GCP(药物临床试验质量管理规范)常见问题FAQ",
        question="ICH E6(R3) 2025版相比E6(R2)有哪些重要更新？质量管理原则、数字化要求和去中心化临床试验(DCT)方面有什么变化？",
        ground_truth="ICH E6(R3) 2025版三大核心更新：1) 质量管理：引入质量源于设计(QbD)理念,强调基于风险的方法和比例性原则；2) 数字化：强化电子源数据、电子签名和计算机化系统要求；3) DCT支持：允许远程知情同意、远程访视等新模式。此外适用范围扩大,涵盖真实世界研究等更广泛的试验类型。比例性原则要求监查、记录等活动复杂程度与试验风险相匹配。",
        needs_decomposition=True,
    ),
    EvalCase2(
        case_id="GCP-FAQ-02",
        doc_source="GCP(药物临床试验质量管理规范)常见问题FAQ",
        question="GCP要求知情同意书必须包含哪些要素？儿童、孕妇、认知障碍者等特殊人群的知情同意有何特殊要求？",
        ground_truth="知情同意书10项要素：试验目的、流程与持续时间、预期风险、预期获益、替代治疗方案、退出权利、数据保密、损害补偿、联系方式、自愿声明。特殊人群要求：儿童须获得法定监护人书面同意+儿童同意(Assent)；孕妇需额外说明对胎儿风险；认知障碍者由法定代理人签署；紧急情况需伦理委员会预先批准特殊程序。",
    ),
    EvalCase2(  # [复合问题] "SAE定义" + "报告时限区别" + "中国特殊要求"三个子问题
        case_id="GCP-FAQ-03",
        doc_source="GCP(药物临床试验质量管理规范)常见问题FAQ",
        question="严重不良事件(SAE)的定义是什么？致死或危及生命的SAE和其他SAE的报告时限有何区别？中国对研究者的SAE报告有何特殊要求？",
        ground_truth="SAE定义：导致死亡、危及生命、需住院或延长住院、致残、先天畸形、需医疗干预防止上述情况。报告时限：致死/危及生命SAE申办者7天内报告+8天完整报告；其他SAE 15天内报告。中国特殊要求：研究者须在24小时内向伦理委员会和申办者报告。SUSAR(可疑非预期严重不良反应)还需更新研究者手册并通知所有参与研究者。",
        needs_decomposition=True,
    ),
    EvalCase2(  # [复合问题] "ALCOA+内容" + "数据质量核心要求" + "可追溯性和完整性"三个子问题
        case_id="GCP-FAQ-04",
        doc_source="GCP(药物临床试验质量管理规范)常见问题FAQ",
        question="ALCOA+原则包括哪些内容？临床试验数据质量的核心要求是什么？如何确保数据的可追溯性和完整性？",
        ground_truth="ALCOA+原则：Attributable(可归因)、Legible(清晰)、Contemporaneous(同步)、Original(原始)、Accurate(准确)+Complete(完整)、Consistent(一致)、Enduring(持久)、Available(可用)。数据质量核心：通过源数据核查(SDV)、审计追踪、电子签名验证确保数据可靠性。可追溯性通过记录谁、何时、做了什么、为什么来实现,完整性通过定期备份和灾难恢复计划保障。",
        needs_decomposition=True,
    ),
    EvalCase2(  # [复合问题] "SDV定义" + "监查策略类型" + "RBM/CSM适用场景"三个子问题
        case_id="GCP-FAQ-05",
        doc_source="GCP(药物临床试验质量管理规范)常见问题FAQ",
        question="源数据核查(SDV)是什么？临床试验监查策略有哪些类型？基于风险的监查(RBM)和集中统计监查(CSM)分别适用于什么场景？",
        ground_truth="SDV是监查员将病例报告表(CRF)数据与原始记录比对的过程。监查策略5种类型：1) 全面监查(100% SDV,高风险试验)；2) 基于风险监查(RBM,聚焦关键数据和流程)；3) 集中统计监查(CSM,统计分析检测数据异常)；4) 远程监查(通过电子系统)；5) 混合监查(现场+远程结合)。RBM适用于多中心大规模试验,CSM适用于数据量大需模式识别的试验。",
        needs_decomposition=True,
    ),

    # ── PV (5题) ──────────────────────────────────────────────────────────────
    EvalCase2(
        case_id="PV-01",
        doc_source="药品不良反应与药物警戒常见问题 FAQ",
        question="药品上市许可持有人（MAH）获知严重不良反应后应在多少天内报告？死亡或群体不良事件呢？",
        ground_truth="MAH获知严重ADR后需在15天内报告；死亡或群体不良事件需立即报告（3天内）；一般ADR在获知后30天内报告。医疗机构发现新的/严重ADR需在15天内报告，死亡病例需立即报告。",
    ),
    EvalCase2(
        case_id="PV-02",
        doc_source="药品不良反应与药物警戒常见问题 FAQ",
        question="个体病例安全报告（ICSR）必须包含哪四个要素才能被视为有效报告？",
        ground_truth="ICSR必须包含四个要素：1.可识别的患者（至少一个患者标识信息如首字母缩写、年龄、性别）；2.可识别的报告者（至少一个报告人联系方式）；3.可疑药品（药品通用名或商品名）；4.不良事件（对不良反应的描述）。缺少任一要素则报告无效。",
    ),
    EvalCase2(
        case_id="PV-03",
        doc_source="药品不良反应与药物警戒常见问题 FAQ",
        question="A型不良反应和B型不良反应的主要区别是什么？请举例说明。",
        ground_truth="A型（增强型）：药理作用增强，可预测，剂量依赖，发生率高，死亡率低，如华法林出血、胰岛素低血糖。B型（异质型）：与药理作用无关，不可预测，与剂量无关，发生率低，死亡率高，如青霉素过敏性休克、恶性高热。",
    ),
    EvalCase2(
        case_id="PV-04",
        doc_source="药品不良反应与药物警戒常见问题 FAQ",
        question="判断药品与不良事件之间的因果关系需要考虑哪几个核心要素？",
        ground_truth="因果关系判断的核心要素包括：1.时间顺序（用药在前反应在后）；2.去激发（停药后反应是否改善）；3.再激发（再次用药后反应是否重现）；4.生物学合理性（是否符合已知药理机制）；5.排除其他原因（疾病本身、合并用药等）；6.文献支持；7.剂量-反应关系。",
    ),
    EvalCase2(
        case_id="PV-05",
        doc_source="药品不良反应与药物警戒常见问题 FAQ",
        question="AI和NLP技术在药物警戒中的主要应用场景有哪些？",
        ground_truth="AI/NLP在药物警戒中的应用包括：ICSR自动提取（从文献/电子病历识别报告要素）、不良事件编码（BERT文本分类至MedDRA PT，准确率>85%）、因果关系评估（知识图谱+规则引擎）、信号检测（深度学习+时序分析）、文献监测、重复报告检测、智能问答（RAG+LLM）。",
    ),
]

ALL_MED_CASES = MED_CASES
SIMPLE_MED_CASES = [c for c in MED_CASES if not c.needs_decomposition]
COMPOUND_MED_CASES = [c for c in MED_CASES if c.needs_decomposition]


def get_cases_by_prefix(prefix: str) -> List[EvalCase2]:
    """按 case_id 前缀过滤，如 'ICH-GCP' / 'NMPA-GCP' / 'PV' 等。"""
    return [c for c in MED_CASES if c.case_id.startswith(prefix)]
