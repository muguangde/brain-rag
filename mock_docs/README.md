# mock_docs — 文档入库目录

本目录用于存放待入库的知识文档。

## 目录结构

```
mock_docs/
└── output/
    └── result/     ← MinerU 处理后的 Markdown 文件，入库从这里读取
```

## 推荐工作流

```
原始 PDF / Word
    │
    ▼
MinerU 处理（转 Markdown）
    │
    ▼
放入 mock_docs/output/result/
    │
    ▼
python -m scripts.ingest_mock_docs
```

## 入库命令

```bash
# 入库 output/result 下所有文件（自动跳过已入库）
python -m scripts.ingest_mock_docs

# 强制重新入库
python -m scripts.ingest_mock_docs --force

# 指定部门
python -m scripts.ingest_mock_docs --dept research --tags research,public
```

支持格式：`.md` `.txt` `.pdf` `.docx`

> `output/` 目录已加入 `.gitignore`，不会提交到 git。
