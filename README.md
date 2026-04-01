# Brain-RAG：企业级类脑知识库系统

基于**信息热力学**的企业 RAG 系统，面向艾科智汇内部知识管理（公司业务文档 + 学术论文）。

核心机制：知识 chunk 按活力值动态分布于 Hot / Warm / Cold 三个分区，通过级联检索和 Brain-Pulse 夜间记忆重组，实现类脑知识自适应。

---

## 技术栈

| 层次 | 组件 |
|------|------|
| 向量数据库 | Milvus 2.4+（远程共享实例，无需本地 Docker） |
| Embedding | BAAI/bge-m3（稠密 + 稀疏双向量） |
| Reranker | BAAI/bge-reranker-v2-m3 |
| LLM | 阿里云千问（qwen-plus / qwen-max / qwen-turbo） |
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
# Milvus 远程共享实例（团队公用，无需本地 Docker）
MILVUS_HOST=121.43.142.46
MILVUS_PORT=19530
MILVUS_COLLECTION=brain_rag_test
MILVUS_USER=root
MILVUS_PASSWORD=your_password

DASHSCOPE_API_KEY=sk-xxx
QWEN_MODEL=qwen-plus
```

> **Milvus 说明**：项目使用远程共享 Milvus 实例（`121.43.142.46:19530`），**本地无需安装 Docker 或启动任何容器**，直接配置 `.env` 即可连接。

### 4. 初始化 Milvus Collection

```bash
python -m scripts.init_milvus
```

### 5. 启动后端 API

> **首次启动说明**：BGE-M3 和 BGE-Reranker 模型（共约 4GB）会在**服务启动时自动触发下载**，下载完成后缓存于 `models/` 目录。下载来源取决于网络环境，见下方「模型下载」章节。

```bash
# 生产/调试模式（模型只加载一次，推荐）
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 开发模式（文件变更自动重载，模型会随 worker 重启而重新加载）
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

> **Windows 注意**：若 `localhost:8000` 被其他进程（如 Cursor IDE）占用，改用其他端口如 `--port 8001`，并同步修改 `frontend/vite.config.ts` 中的 proxy target。

### 6. 启动前端

```bash
cd frontend
npm install
npm run dev
```

访问 http://localhost:3000

---

## 原生部署脚本（复用本地依赖）

适用场景：你已经手工准备好依赖，只想一键启动/停止服务。

### 前置条件

- 已存在后端虚拟环境：`./.venv`（且可正常 `import fastapi/uvicorn` 等依赖）
- 已安装前端依赖：`frontend/node_modules`
- 已配置 `./.env`

> `deploy-native.sh` 不会安装依赖，只会校验并启动服务。

### 部署（公网可访问）

```bash
cd /opt/project/brain-rag
./deploy-native.sh
```

默认监听：

- 前端：`0.0.0.0:3000`
- 后端：`0.0.0.0:8000`

脚本会输出本地/LAN/公网访问地址，并将 pid 写入 `.deploy-native/`，日志写入：

- `logs/frontend.native.log`
- `logs/backend.native.log`

如果要修改端口，可以用环境变量：

```bash
BACKEND_PORT=8000 FRONTEND_PORT=3000 ./deploy-native.sh
```

### 卸载（停止服务）

```bash
cd /opt/project/brain-rag
./uninstall-native.sh
```

该命令会停止前后端进程，并清理 `.deploy-native/` 与 native 日志文件。

### 卸载并清理依赖（可选）

```bash
cd /opt/project/brain-rag
./uninstall-native.sh --purge
```

会额外删除：

- `./.venv`
- `frontend/node_modules`

### 公网访问注意事项

- 云服务器安全组放行 TCP `3000`、`8000`
- 系统防火墙放行 TCP `3000`、`8000`

---

## 模型下载

BGE-M3（Embedding）和 BGE-Reranker-v2-M3（精排）模型在**服务首次启动时自动下载**，缓存于项目根目录的 `models/` 下（不提交 git）。

若自动下载失败，可手动执行以下命令：

### 国内网络（使用 hf-mirror.com 镜像，关闭梯子）

```bash
# Linux / macOS
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=./models
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"

# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HOME = ".\models"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```

### 海外网络（直连 HuggingFace 官方，开启梯子）

```bash
# Linux / macOS
export HF_HOME=./models
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"

# Windows PowerShell
$env:HF_HOME = ".\models"
Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```

> 下载支持断点续传，中断后重新执行同一命令即可继续。完整下载约需 BGE-M3（2.3GB）+ BGE-Reranker（1.1GB）。

---

## 跨平台兼容说明

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| Windows 上 HuggingFace 缓存无法使用符号链接 | Windows 默认不支持 symlink | 开启「开发者模式」或以管理员运行 Python；或设置 `HF_HUB_DISABLE_SYMLINKS_WARNING=1` 忽略警告（不影响功能） |
| PyTorch 无法使用 GPU（`cuda.is_available()=False`） | 安装的是 CPU 版 torch | 重装 CUDA 版：`pip uninstall torch -y && pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| macOS ARM（M 系列芯片）模型加载慢 | FlagEmbedding 的 `use_fp16=True` 在 MPS 上有兼容问题 | 项目已根据设备自动选择 `device`，M 系列会使用 `mps` 或 `cpu` |
| Windows PowerShell 不支持 `&&` 连接命令 | PowerShell 语法差异 | 用 `;` 替代 `&&`，或分行执行 |

---

## 文档入库流程

### 推荐流程（PDF / Word / 复杂格式）

```
原始文档（PDF/Word）
    │
    ▼
[MinerU 预处理]     # 将 PDF 转换为结构化 Markdown
    │
    ▼
data/output/        # 将文档放入此目录
    │
    ▼
[入库流水线]        # ETL：解析 -> 分块 -> 向量化 -> 写入 Milvus
```

### 支持的文件格式

| 格式 | 说明 |
|------|------|
| `.md` | Markdown（推荐，MinerU 输出格式，解析质量最佳） |
| `.txt` | 纯文本 |
| `.pdf` | PDF（通过 unstructured 解析，复杂版式建议先过 MinerU） |
| `.docx` | Word 文档（通过 unstructured 解析） |

### 批量入库（目录）

```bash
# 入库 data/output/ 下所有支持格式的文件（自动跳过已入库）
python -m scripts.ingest_docs

# 指定其他目录
python -m scripts.ingest_docs --dir /path/to/your/docs

# 指定部门和访问标签
python -m scripts.ingest_docs --dept research --tags research,public

# 强制重新入库（忽略去重）
python -m scripts.ingest_docs --force
```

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
│   ├── ingest_docs.py      # 批量入库脚本（支持 .md .txt .pdf .docx）
│   └── check_llm.py        # LLM 连通性测试
├── data/
│   └── output/             # 待入库文档（.md/.txt/.pdf/.docx，不提交 git）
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
# 单次执行记忆重组（默认读取 BRAIN_PULSE_USE_MOCK）
.venv/bin/python scheduler.py
```

### 运行模式

- **立即执行一次**：`scheduler.py`（不带 `--schedule`）
- **进程内定时调度**：`scheduler.py --schedule`（默认每天 `02:00`）
- 生产环境建议设置：`BRAIN_PULSE_USE_MOCK=0`

### 后台启动（SSH 断开后继续运行）

```bash
cd /opt/project/brain-rag
nohup env BRAIN_PULSE_USE_MOCK=0 .venv/bin/python -c "from scheduler import schedule_daily; schedule_daily(2, 0)" > logs/scheduler.daemon.log 2>&1 &
```

查看状态与日志：

```bash
ps -ef | grep "schedule_daily(2, 0)" | grep -v grep
tail -f /opt/project/brain-rag/logs/scheduler.daemon.log
```

停止该后台调度：

```bash
pkill -f "from scheduler import schedule_daily; schedule_daily(2, 0)"
```

### 使用 crontab（推荐，系统级定时）

```bash
crontab -e
```

添加一行（每天凌晨 2 点）：

```cron
0 2 * * * cd /opt/project/brain-rag && BRAIN_PULSE_USE_MOCK=0 /opt/project/brain-rag/.venv/bin/python scheduler.py >> /opt/project/brain-rag/logs/cron_brain_pulse.log 2>&1
```

> `crontab` 方式不依赖当前 SSH 会话；服务器重启后也会继续按计划触发。

---

## Brain-Pulse E2E 测试脚本（真实 Milvus）

脚本：`scripts/test_brain_pulse_e2e.py`

用途：将测试文档写入 `.env` 指定的真实 collection（默认 `brain_rag_test_v2`），执行夜间迁移并验证，最后清理测试数据。

### 分段执行（推荐）

```bash
# 1) 清理旧测试数据（若存在）
.venv/bin/python scripts/test_brain_pulse_e2e.py clean

# 2) 入库测试文档 + 注入活跃度 + 构造初始分区
.venv/bin/python scripts/test_brain_pulse_e2e.py ingest

# 3) 执行一次真实迁移任务并打印迁移前后结果
.venv/bin/python scripts/test_brain_pulse_e2e.py run
```

### 一键全流程

```bash
.venv/bin/python scripts/test_brain_pulse_e2e.py all
```

### 可选参数

```bash
.venv/bin/python scripts/test_brain_pulse_e2e.py ingest --doc data/output/brain_pulse_test_mock.md
```

### 结果查看

- 控制台会输出测试子 chunk 的迁移前后状态表
- 夜间任务详细日志：`logs/brain_pulse.log`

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

## 各平台部署说明

### Windows

- 无需安装 Docker，Milvus 使用远程共享实例
- 使用 PowerShell 或 CMD，命令中用 `;` 代替 `&&`
- 若 `localhost:8000` 被占用（如 Cursor 占用），改为 `--port 8001`
- 模型文件（`models/`）体积约 4GB，不提交 git，首次需下载

### macOS

- 无需安装 Docker
- M 系列芯片（Apple Silicon）：`pip install torch` 即可使用 MPS 加速，无需 CUDA
- Intel Mac：行为与 Linux 一致

### Linux（服务器部署）

- 无需 Docker（Milvus 使用远程实例）
- 有 NVIDIA GPU 时安装 CUDA 版 torch 可显著加速推理：
  ```bash
  pip uninstall torch -y
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  ```
- 配置 crontab 运行 Brain-Pulse 定时任务：
  ```bash
  0 2 * * * cd /path/to/brain-rag && .venv/bin/python scheduler.py
  ```
