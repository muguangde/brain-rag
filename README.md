# Brain-RAG：企业级类脑知识库系统

基于**信息热力学**的企业 RAG 系统，面向艾科智汇内部知识管理（公司业务文档 + 学术论文）。

核心机制：知识 chunk 按活力值动态分布于 Hot / Warm / Cold 三个分区，通过级联检索和 Brain-Pulse 夜间记忆重组，实现类脑知识自适应。

---

## 技术栈

| 层次 | 组件 |
|------|------|
| 向量数据库 | Milvus 2.4+（Docker Standalone） |
| Embedding | BAAI/bge-m3（稠密 + 稀疏双向量） |
| Reranker | BAAI/bge-reranker-v2-m3 |
| LLM | 阿里云千问（qwen-plus / qwen-max） |
| PDF 解析 | MinerU（预处理）+ unstructured |
| 文本分块 | LangChain RecursiveCharacterTextSplitter（parent 1200 / child 400） |
| API | FastAPI + Uvicorn |
| 前端 | React + Ant Design + Vite |
| Agent 编排 | 内置链路 / CrewAI（可选） |

---

## 快速开始

### 1. 克隆项目

```bash
git clone <repo_url>
cd brain-rag
```

### 2. 安装 Python 依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入 Milvus 连接信息和 LLM API Key
```

主要配置项：

```ini
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=brain_rag_test
MILVUS_USER=root
MILVUS_PASSWORD=your_password

DASHSCOPE_API_KEY=sk-xxx
QWEN_MODEL=qwen-plus
```

### 4. 启动 Milvus（Docker）

```bash
cd /path/to/milvus
docker compose up -d
# 确认启动
docker ps
```

### 5. 初始化 Milvus Collection

```bash
python -m scripts.init_milvus
```

### 6. 启动后端 API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 7. 启动前端

```bash
cd frontend
npm install
npm run dev
```

访问 http://localhost:3000

---

## 文档入库流程

### 推荐流程（PDF / Word / 复杂格式）

```
原始文档（PDF/Word）
    │
    ▼
[MinerU 预处理]          # 将 PDF 转换为结构化 Markdown
    │
    ▼
mock_docs/output/result/  # 存放处理后的 .md 文件
    │
    ▼
[入库流水线]             # ETL：解析 -> 分块 -> 向量化 -> 写入 Milvus
```

### 批量入库（目录）

```bash
# 入库 mock_docs/output/result/ 下所有文件（自动跳过已入库）
python -m scripts.ingest_mock_docs

# 指定目录
python -m scripts.ingest_mock_docs --dir /path/to/your/docs

# 指定部门和访问标签
python -m scripts.ingest_mock_docs --dir /path/to/docs --dept research --tags research,public

# 强制重新入库（忽略去重）
python -m scripts.ingest_mock_docs --force
```

支持格式：`.md` `.txt` `.pdf` `.docx`

### 单文件入库

```bash
python -m etl.pipeline --file /path/to/doc.md --dept_id research --tags public
```

### 查看入库状态

```bash
# 查询已入库文档列表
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

## 目录结构

```
brain-rag/
├── api/                    # FastAPI 接口层
│   ├── routes/             # query / feedback / admin / etl
│   └── state.py            # Milvus 单例管理
├── agents/                 # Agent 编排
│   ├── orchestrate.py      # 内置链路：Intent -> Guard -> Retrieval -> Rerank -> Synthesis
│   ├── crew_orchestrate.py # CrewAI 链路（USE_CREWAI=1 时启用）
│   └── llm_synthesis.py    # LLM 回答生成
├── core/                   # 核心配置与模型
│   ├── config.py           # 环境变量 + 热力学参数
│   ├── models.py           # Chunk dataclass
│   └── vitality.py         # 活力值计算（信息热力学）
├── etl/                    # ETL 流水线
│   ├── parser.py           # 文档解析（unstructured）
│   ├── splitter.py         # parent/child 双层分块
│   ├── embedder.py         # BGE-M3 稠密 + 稀疏向量
│   └── pipeline.py         # 完整 ETL 编排
├── evolve/                 # 记忆进化
│   ├── brain_pulse.py      # 夜间记忆重组任务
│   └── realtime_updater.py # 实时访问 / 反馈更新
├── retrieval/              # 检索
│   ├── cascade.py          # Hot/Warm/Cold 级联检索 + 断路器
│   └── reranker.py         # BGE-Reranker 精排
├── store/
│   └── milvus_store.py     # Milvus 封装（向量 CRUD + 混合检索）
├── logging_/               # 全链路日志与溯源
├── frontend/               # React 前端（问答 + 管理面板）
├── scripts/                # 工具脚本
│   ├── init_milvus.py      # 初始化 Collection
│   ├── ingest_mock_docs.py # 批量入库脚本
│   └── check_llm.py        # LLM 连通性测试
├── mock_docs/
│   └── output/result/      # MinerU 处理后的 Markdown 文件（入库来源）
├── models/                 # 本地模型缓存（bge-m3 / bge-reranker，不提交 git）
├── logs/                   # 运行日志（不提交 git）
├── scheduler.py            # Brain-Pulse 定时调度
├── requirements.txt
├── .env.example
└── README.md
```

---

## Intent Agent 设计（开发中）

当前 `agents/orchestrate.py` 中已桩好三种查询增强策略，后续完善：

| 策略 | 函数 | 说明 |
|------|------|------|
| HyDE | `_hyde_generate()` | 生成假设性答案用于向量检索，弥补短问题与长文档的语义距离 |
| Step-Back | `_step_back_generate()` | 生成更宏观的退一步问题，提升召回覆盖率 |
| 子问题拆解 | `_decompose_subquestions()` | 将复杂问题拆分为多个子问题分别检索后合并 |

---

## Brain-Pulse 定时任务

```bash
# 单次执行记忆重组
python scheduler.py

# 配置 crontab（每天凌晨 2 点）
0 2 * * * cd /path/to/brain-rag && .venv/bin/python scheduler.py
```

---

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/query` | RAG 问答查询 |
| POST | `/api/feedback` | 点赞 / 点踩 |
| GET | `/api/admin/chunks` | 查看已入库 chunk 列表 |
| GET | `/api/admin/stats` | 分区统计 |
| POST | `/api/admin/promote` | 手动晋升 chunk 到 Hot |
| POST | `/api/admin/move` | 手动迁移分区 |
| POST | `/api/etl/ingest` | 上传文件并入库 |
| GET | `/health` | 服务健康检查 |

---

## Windows 本地部署说明

1. 安装 [Docker Desktop](https://www.docker.com/products/docker-desktop/)，启用 WSL2 后端
2. 拉取 Milvus Docker Compose 配置并启动
3. 安装 Python 3.10+，按上述步骤配置 `.env` 并安装依赖
4. 模型文件（`models/`）体积较大（约 9GB），建议通过工具单独同步，不走 git
