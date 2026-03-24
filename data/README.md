# data — 文档入库目录

本目录用于存放待入库的知识文档。

## 目录结构

```
data/
└── output/     ← 将文档放在这里，入库脚本从此处读取
```

## 支持的文件格式

| 格式 | 说明 |
|------|------|
| `.md` | Markdown（推荐，MinerU 输出格式） |
| `.txt` | 纯文本 |
| `.pdf` | PDF（通过 unstructured 解析） |
| `.docx` | Word 文档（通过 unstructured 解析） |

> **推荐格式**：对于 PDF / Word 等复杂文档，建议先用 [MinerU](https://github.com/opendatalab/MinerU) 预处理转为 `.md`，再放入 `output/` 入库，效果更好。

## 推荐工作流

```
原始 PDF / Word
    │
    ▼
MinerU 处理（转 Markdown）
    │
    ▼
放入 data/output/
    │
    ▼
python -m scripts.ingest_docs
```

## 入库命令

```bash
# 入库 data/output/ 下所有支持格式的文件（自动跳过已入库）
python -m scripts.ingest_docs

# 强制重新入库（忽略去重）
python -m scripts.ingest_docs --force

# 指定部门和标签
python -m scripts.ingest_docs --dept research --tags research,public

# 指定其他目录
python -m scripts.ingest_docs --dir /path/to/your/docs
```

> `output/` 目录中的文档内容不提交 git（已加入 `.gitignore`）。
