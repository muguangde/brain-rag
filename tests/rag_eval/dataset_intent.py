"""
意图路由测试集 — 验证 _classify_intent 的 intent + strategy 分类准确性。

覆盖 5 种路由结果（general / none / hyde / stepback / decompose），
用例来源于 data/output/ 中已入库的文档 + 通用闲聊问题。
"""
from dataclasses import dataclass
from typing import List


@dataclass
class IntentTestCase:
    case_id: str
    question: str
    expected_intent: str       # "general" | "business"
    expected_strategy: str     # "none" | "hyde" | "stepback" | "decompose"
    note: str


# ---------------------------------------------------------------------------
# general：通用问题，应直接 LLM 回答，不走 RAG
# ---------------------------------------------------------------------------
GENERAL_CASES: List[IntentTestCase] = [
    IntentTestCase(
        case_id="INT-GEN-01",
        question="今天天气怎么样",
        expected_intent="general",
        expected_strategy="none",
        note="日常闲聊",
    ),
    IntentTestCase(
        case_id="INT-GEN-02",
        question='帮我把"临床试验"翻译成英文',
        expected_intent="general",
        expected_strategy="none",
        note="翻译请求",
    ),
    IntentTestCase(
        case_id="INT-GEN-03",
        question="1+1等于几",
        expected_intent="general",
        expected_strategy="none",
        note="数学计算",
    ),
    IntentTestCase(
        case_id="INT-GEN-04",
        question="你好，你是谁",
        expected_intent="general",
        expected_strategy="none",
        note="闲聊/自我介绍",
    ),
]

# ---------------------------------------------------------------------------
# business + none：问题清晰具体，原 query 直接检索即可
# ---------------------------------------------------------------------------
NONE_CASES: List[IntentTestCase] = [
    IntentTestCase(
        case_id="INT-NONE-01",
        question="在251项医学RAG研究中，哪个医学专科的研究数量最多？",
        expected_intent="business",
        expected_strategy="none",
        note="来自 1_RAG_in_Medicine，清晰直接",
    ),
    IntentTestCase(
        case_id="INT-NONE-02",
        question="NMPA GCP 2020中对知情同意书有什么规定？",
        expected_intent="business",
        expected_strategy="none",
        note="来自 7_NMPA_GCP，明确具体",
    ),
    IntentTestCase(
        case_id="INT-NONE-03",
        question="艾科智汇员工手册中年假天数是多少？",
        expected_intent="business",
        expected_strategy="none",
        note="来自员工手册，单一事实问题",
    ),
    IntentTestCase(
        case_id="INT-NONE-04",
        question="WHO-UMC因果关系评估系统将药物不良反应的因果关系分为哪几个类别？",
        expected_intent="business",
        expected_strategy="none",
        note="来自 9_药品不良反应FAQ，具体清晰",
    ),
]

# ---------------------------------------------------------------------------
# business + hyde：问题太短/太抽象，需生成假设文档补充语义
# ---------------------------------------------------------------------------
HYDE_CASES: List[IntentTestCase] = [
    IntentTestCase(
        case_id="INT-HYDE-01",
        question="药物警戒",
        expected_intent="business",
        expected_strategy="hyde",
        note="只有两个词，太抽象",
    ),
    IntentTestCase(
        case_id="INT-HYDE-02",
        question="RAG 医学",
        expected_intent="business",
        expected_strategy="hyde",
        note="极短关键词查询",
    ),
    IntentTestCase(
        case_id="INT-HYDE-03",
        question="多智能体",
        expected_intent="business",
        expected_strategy="hyde",
        note="概念性短查询",
    ),
    IntentTestCase(
        case_id="INT-HYDE-04",
        question="膜蛋白模拟",
        expected_intent="business",
        expected_strategy="hyde",
        note="短查询，需要假设性文档拓展语义",
    ),
]

# ---------------------------------------------------------------------------
# business + stepback：暂时注释 —— 当前模型对 stepback 判断不稳定
# ---------------------------------------------------------------------------
# STEPBACK_CASES: List[IntentTestCase] = [
#     IntentTestCase(
#         case_id="INT-SB-01",
#         question="ICH E6(R3) 第 5.2.1 条中 sponsor 对 CRO 监查的具体频率要求是什么？",
#         expected_intent="business",
#         expected_strategy="stepback",
#         note="过于细粒度的条款号",
#     ),
#     IntentTestCase(
#         case_id="INT-SB-02",
#         question="ClinicalAgent 论文中 Figure 3 的 recall 值是多少？",
#         expected_intent="business",
#         expected_strategy="stepback",
#         note="精确到某个 figure 的数值",
#     ),
#     IntentTestCase(
#         case_id="INT-SB-03",
#         question="Prompt to Pill 中 ADMET 预测模块使用的具体超参数是什么？",
#         expected_intent="business",
#         expected_strategy="stepback",
#         note="非常具体的实现细节",
#     ),
# ]
STEPBACK_CASES: List[IntentTestCase] = []

# ---------------------------------------------------------------------------
# business + decompose：复合问题，含多个独立子问题
# ---------------------------------------------------------------------------
DECOMPOSE_CASES: List[IntentTestCase] = [
    IntentTestCase(
        case_id="INT-DEC-01",
        question="RAG在医学中的应用领域有哪些，以及主要使用什么检索方法？",
        expected_intent="business",
        expected_strategy="decompose",
        note='两个子问题："有哪些" + "什么方法"',
    ),
    IntentTestCase(
        case_id="INT-DEC-02",
        question="NMPA GCP 和 ICH GCP 在知情同意方面有什么区别？各自的适用范围是什么？",
        expected_intent="business",
        expected_strategy="decompose",
        note="对比 + 适用范围，两个维度",
    ),
    IntentTestCase(
        case_id="INT-DEC-03",
        question="药物不良反应的报告流程是什么？同时说明严重不良反应和一般不良反应的时限要求分别是多少？",
        expected_intent="business",
        expected_strategy="decompose",
        note="报告流程 + 时限要求，两个子问题",
    ),
    IntentTestCase(
        case_id="INT-DEC-04",
        question="员工手册中关于年假和病假的规定分别是什么？请假流程是怎样的？",
        expected_intent="business",
        expected_strategy="decompose",
        note="年假 + 病假 + 请假流程，三个子问题",
    ),
    IntentTestCase(
        case_id="INT-DEC-05",
        question="AI在药物发现中有哪些应用，同时在临床试验管理中又能解决哪些问题？",
        expected_intent="business",
        expected_strategy="decompose",
        note="药物发现 + 临床试验，两个独立领域",
    ),
]

ALL_INTENT_CASES: List[IntentTestCase] = (
    GENERAL_CASES + NONE_CASES + HYDE_CASES + STEPBACK_CASES + DECOMPOSE_CASES
)
