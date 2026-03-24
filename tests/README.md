# 单元测试

## 运行方式

```bash
# 全部测试
pytest tests/ -v

# 指定文件
pytest tests/test_query.py -v

# 指定用例
pytest tests/test_query.py::TestQueryAPI::test_query_basic -v

# 显示 print
pytest tests/ -v -s
```

## 测试说明

| 文件 | 说明 |
|------|------|
| `test_milvus_rebuild.py` | 向量库 rebuild：Mock 构建、Milvus 初始化（需 Milvus 运行） |
| `test_llm.py` | LLM 配置与可用性 |
| `test_query.py` | 模拟前端 POST /api/query，如「差旅报销标准是什么」 |

## 依赖

- Milvus 测试需 localhost:19530 运行 Milvus
- LLM 真实调用测试需配置 DASHSCOPE_API_KEY 或 OPENAI_API_KEY
