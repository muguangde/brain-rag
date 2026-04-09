"""
NER 脱敏守卫 测试脚本
覆盖：正则检测 / GLiNER NER 检测 / 混合检测 / 各脱敏级别 / desensitize_sources / 边界情况

用法：
  cd /opt/project/brain-rag
  .venv/bin/python -m pytest tests/test_ner_guard.py -v -s
"""
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.guard.ner_guard import (
    _detect_entities,
    _detect_ner_entities,
    desensitize,
    desensitize_sources,
    SensitiveEntity,
    DESENSITIZE_LEVELS,
)

# ===================================================================
# 测试文本
# ===================================================================

MIXED_TEXT = (
    "技术部李华林的手机号是13812345678，邮箱lihl@techcorp.com，"
    "身份证号110101199003075678，"
    "家住北京市海淀区中关村南大街5号，"
    "曾任职于艾科智汇科技有限公司。"
)

REGEX_ONLY_TEXT = "请联系13912345678或发送邮件到support@example.com"

NER_ONLY_TEXT = "张三在上海市浦东新区工作，他的公司是腾讯科技有限公司。"

EMPTY_TEXT = ""

CLEAN_TEXT = "今天天气真好，适合出去散步。"


# ===================================================================
# 1. 正则检测
# ===================================================================

def test_regex_phone():
    entities = _detect_entities("我的手机号是13812345678")
    phones = [e for e in entities if e.label == "PHONE"]
    assert len(phones) >= 1
    assert phones[0].text == "13812345678"
    print(f"  [PASS] PHONE: {phones[0].text} @ [{phones[0].start}:{phones[0].end}]")


def test_regex_idcard():
    entities = _detect_entities("身份证110101199003075678")
    ids = [e for e in entities if e.label == "IDCARD"]
    assert len(ids) >= 1
    assert "110101199003075678" in ids[0].text
    print(f"  [PASS] IDCARD: {ids[0].text}")


def test_regex_email():
    entities = _detect_entities("邮箱是test@example.com")
    emails = [e for e in entities if e.label == "EMAIL"]
    assert len(emails) >= 1
    assert "test@example.com" in emails[0].text
    print(f"  [PASS] EMAIL: {emails[0].text}")


# ===================================================================
# 2. GLiNER NER 检测
# ===================================================================

def test_ner_person():
    entities = _detect_ner_entities("技术部的李华林今天来报到了。")
    persons = [e for e in entities if e.label == "PERSON"]
    print(f"  NER PERSON results: {[(e.text, e.label) for e in entities]}")
    assert any("李华林" in e.text for e in persons), f"Expected '李华林' in {persons}"


def test_ner_location():
    entities = _detect_ner_entities("他住在北京市海淀区中关村南大街5号。")
    addrs = [e for e in entities if e.label == "ADDRESS"]
    print(f"  NER ADDRESS results: {[(e.text, e.label) for e in entities]}")
    assert len(addrs) >= 1, f"Expected at least 1 ADDRESS, got {addrs}"


def test_ner_organization():
    entities = _detect_ner_entities("他在艾科智汇科技有限公司上班。")
    orgs = [e for e in entities if e.label == "ORGANIZATION"]
    print(f"  NER ORG results: {[(e.text, e.label) for e in entities]}")
    assert len(orgs) >= 1, f"Expected at least 1 ORGANIZATION, got {orgs}"


# ===================================================================
# 3. 混合检测（正则 + NER）
# ===================================================================

def test_mixed_detection():
    entities = _detect_entities(MIXED_TEXT)
    labels = {e.label for e in entities}
    print(f"  Mixed entities: {[(e.text, e.label) for e in entities]}")
    assert "PHONE" in labels, "Missing PHONE"
    assert "EMAIL" in labels, "Missing EMAIL"
    assert "IDCARD" in labels, "Missing IDCARD"
    # NER 语义实体（至少命中一个）
    ner_labels = labels & {"PERSON", "ADDRESS", "ORGANIZATION"}
    assert len(ner_labels) >= 1, f"Expected at least 1 NER entity, got labels={labels}"


# ===================================================================
# 4. 脱敏级别
# ===================================================================

def test_desensitize_full():
    result, records = desensitize(MIXED_TEXT, level="full")
    print(f"  [full] desensitized: {result}")
    print(f"  [full] records: {records}")
    assert "13812345678" not in result
    assert "110101199003075678" not in result
    assert "lihl@techcorp.com" not in result
    assert len(records) >= 3


def test_desensitize_partial():
    result, records = desensitize(MIXED_TEXT, level="partial")
    print(f"  [partial] desensitized: {result}")
    print(f"  [partial] records: {records}")
    assert "13812345678" not in result
    assert "110101199003075678" not in result
    # partial 级别不脱敏 EMAIL
    assert "lihl@techcorp.com" in result


def test_desensitize_none():
    result, records = desensitize(MIXED_TEXT, level="none")
    assert result == MIXED_TEXT
    assert records == []


# ===================================================================
# 5. desensitize_sources
# ===================================================================

def test_desensitize_sources():
    sources = [
        {"content": "联系人李华林，电话13812345678", "parent_content": "公司通讯录"},
        {"content": "无敏感信息", "parent_content": ""},
    ]
    result = desensitize_sources(sources, level="full")
    print(f"  sources[0].content: {result[0]['content']}")
    assert "13812345678" not in result[0]["content"]


# ===================================================================
# 6. 边界情况
# ===================================================================

def test_empty_text():
    result, records = desensitize(EMPTY_TEXT, level="full")
    assert result == ""
    assert records == []


def test_clean_text():
    result, records = desensitize(CLEAN_TEXT, level="full")
    print(f"  clean text result: {result}")
    assert result == CLEAN_TEXT or len(records) == 0


# ===================================================================
# 直接运行时的汇总输出
# ===================================================================

if __name__ == "__main__":
    tests = [
        ("正则-手机号", test_regex_phone),
        ("正则-身份证", test_regex_idcard),
        ("正则-邮箱", test_regex_email),
        ("NER-人名", test_ner_person),
        ("NER-地址", test_ner_location),
        ("NER-组织", test_ner_organization),
        ("混合检测", test_mixed_detection),
        ("脱敏-full", test_desensitize_full),
        ("脱敏-partial", test_desensitize_partial),
        ("脱敏-none", test_desensitize_none),
        ("脱敏-sources", test_desensitize_sources),
        ("边界-空文本", test_empty_text),
        ("边界-无敏感", test_clean_text),
    ]

    print("=" * 60)
    print("NER 脱敏守卫 测试")
    print("=" * 60)

    passed = 0
    failed = 0
    t0 = time.time()
    for name, fn in tests:
        try:
            print(f"\n[TEST] {name}")
            fn()
            print(f"  => PASS")
            passed += 1
        except Exception as ex:
            print(f"  => FAIL: {ex}")
            failed += 1

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"总计: {passed} passed, {failed} failed, 耗时 {elapsed:.1f}s")
    print(f"{'=' * 60}")
    sys.exit(1 if failed else 0)
