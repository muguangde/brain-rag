# 企业级类脑 RAG 知识库 - 初始化与运行测试

本文档逐步说明如何激活环境、安装依赖、启动前后端，并验证项目运行是否成功。

---

## 一、环境准备

### 1.1 进入项目目录

```bash
cd /path/to/brain-rag
```

### 1.2 创建并激活虚拟环境

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1
```

激活后，命令行前会显示 `(.venv)`。

### 1.3 检查 Python 版本

```bash
python --version
# 建议 Python 3.10+
```

---

## 二、后端依赖安装

### 2.1 安装 Python 依赖

```bash
pip install -r requirements.txt
```

若部分依赖安装失败，可先安装核心包：

```bash
pip install fastapi uvicorn pymilvus python-dotenv openai FlagEmbedding langchain-text-splitters
```

### 2.2 验证后端依赖

```bash
python -c "
from fastapi import FastAPI
from pymilvus import connections
from FlagEmbedding import BGEM3FlagModel
print('核心依赖可用')
"
```

---

## 2.3 LLM 配置（千问）

1. 复制环境变量模板并填入 API Key：

   ```bash
   cp .env.example .env
   # 编辑 .env，填入：
   # DASHSCOPE_API_KEY=sk-xxx
   # MILVUS_USER=root
   # MILVUS_PASSWORD=your_password
   ```

2. 千问 API Key 获取：阿里云控制台 → 百炼 Model Studio → API-KEY

3. 可选：`USE_CREWAI=1` 启用 CrewAI Agent 编排，默认使用内置编排链路。

---

## 三、Milvus 初始化

### 3.1 确认 Milvus 已启动

```bash
docker ps
# 应看到 milvus、milvus-etcd、milvus-minio 三个容器均为 healthy
```

### 3.2 初始化 Collection

```bash
python -m scripts.init_milvus
```

成功时输出：

```
[OK] 连通成功
[OK] Collection 'brain_rag_test' 已创建（dense + sparse 双向量索引）
```

重建 Collection（会删除旧数据）：

```bash
python -m scripts.init_milvus --drop
```

指定地址或 Collection 名：

```bash
python -m scripts.init_milvus --host 127.0.0.1 --port 19530 --collection my_collection
```

---

## 四、文档入库

### 4.1 准备文档

将经 MinerU 处理后的 Markdown 文件放入：

```
mock_docs/output/result/
```

### 4.2 执行批量入库

```bash
# 入库 mock_docs/output/result/ 下所有文件（自动去重跳过已入库）
python -m scripts.ingest_mock_docs

# 指定目录
python -m scripts.ingest_mock_docs --dir /path/to/your/docs

# 指定部门和标签
python -m scripts.ingest_mock_docs --dept research --tags research,public

# 强制重新入库（忽略去重）
python -m scripts.ingest_mock_docs --force
```

### 4.3 验证入库结果

```bash
python -c "
import sys; sys.path.insert(0,'.')
from store.milvus_store import MilvusCollection
col = MilvusCollection()
res = col._col.query(expr='doc_source != \"\"', output_fields=['doc_source'], limit=1000)
sources = sorted({r['doc_source'] for r in res})
print(f'已入库 {len(sources)} 篇文档：')
for s in sources: print(' -', s)
"
```

---

## 五、启动后端 API

```bash
# 在项目根目录，虚拟环境已激活
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 开发模式（代码变更自动重载）
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

成功时输出：

```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

验证接口：

```bash
# 健康检查
curl http://localhost:8000/health

# 知识问答
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"艾科智汇的主要业务是什么","user_id":"default"}'
```

问答接口应返回包含 `answer`、`trace_id`、`sources`、`confidence` 的 JSON。

---

## 六、前端启动

```bash
cd frontend
npm install
npm run dev
```

成功时输出：

```
  VITE v5.x.x  ready in xxx ms
  ➜  Local:   http://localhost:3000/
```

浏览器访问 `http://localhost:3000`：
- **知识问答**：输入问题，查看答案与溯源
- **管理面板**：查看分区统计、已入库文档、活力值等

> 前端通过 Vite 代理将 `/api` 请求转发到 `http://localhost:8000`，需**先启动后端**再访问前端。

---

## 七、完整启动流程小结

| 步骤 | 命令 | 说明 |
|------|------|------|
| 1 | `source .venv/bin/activate` | 激活虚拟环境 |
| 2 | `pip install -r requirements.txt` | 安装后端依赖 |
| 3 | `docker compose up -d`（Milvus 目录） | 启动 Milvus |
| 4 | `python -m scripts.init_milvus` | 初始化 Collection |
| 5 | `python -m scripts.ingest_mock_docs` | 入库文档 |
| 6 | `uvicorn api.main:app --host 0.0.0.0 --port 8000` | 启动后端 |
| 7 | `cd frontend && npm install && npm run dev` | 启动前端 |
| 8 | 浏览器访问 `http://localhost:3000` | 测试问答 |

---

## 八、Brain-Pulse 定时任务

```bash
# 单次手动执行记忆重组
python scheduler.py

# 配置 crontab（每天凌晨 2 点）
0 2 * * * cd /path/to/brain-rag && .venv/bin/python scheduler.py
```

---

## 九、日志

- 日志文件：`logs/brain_rag.log`（自动轮转，单文件最大 10MB）
- 控制台同时输出
- 配置：`.env` 中 `LOG_DIR=logs`、`LOG_LEVEL=INFO`

---

## 十、常见问题

### Q1: 回答是拼接的文档片段，没有用 LLM 生成

- 检查 `.env` 是否配置 `DASHSCOPE_API_KEY`
- 验证配置：
  ```bash
  python -c "from core.llm_config import load_llm_config; print(load_llm_config())"
  ```

### Q2: Milvus 连接失败

- 确认容器状态：`docker ps`（milvus 应为 healthy）
- 检查 `.env` 中 `MILVUS_HOST`、`MILVUS_PORT`、`MILVUS_USER`、`MILVUS_PASSWORD` 是否正确

### Q3: 检索结果为空

- 确认已执行入库脚本且有数据：`python -m scripts.ingest_mock_docs`
- 检查 `MILVUS_COLLECTION` 是否与 `init_milvus` 时一致
- 确认 bge-m3 模型已加载（日志中看到 `BAAI/bge-m3 加载成功`）

### Q4: 前端请求 404 或网络错误

- 确认后端已在 `http://localhost:8000` 运行
- 检查 `frontend/vite.config.ts` 中 proxy 配置是否指向 `http://localhost:8000`

### Q5: pymilvus 或 FlagEmbedding 安装失败

- pymilvus 版本需与 Milvus 2.4+ 匹配：`pip install "pymilvus>=2.4.0"`
- FlagEmbedding 需要 torch：`pip install torch FlagEmbedding`

### Q6: FlagEmbedding 报 is_torch_fx_available 导入错误

- 项目已内置 `core.compat` 补丁，启动时自动应用
- 若仍失败：`pip install "transformers==4.46.1" && pip install FlagEmbedding`

### Q7: 模型加载慢或报 403 错误（中国大陆网络）

- 在 `.env` 中设置镜像：`HF_ENDPOINT=https://hf-mirror.com`
- 或将模型下载到 `models/` 目录，设置 `HF_HOME=./models`
