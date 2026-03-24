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

> **项目使用远程共享 Milvus 实例，无需本地安装 Docker。** 直接配置 `.env` 后执行初始化即可。

### 3.1 配置远程 Milvus 连接

在 `.env` 中填写（`.env.example` 中已有示例）：

```ini
MILVUS_HOST=121.43.142.46
MILVUS_PORT=19530
MILVUS_COLLECTION=brain_rag_test
MILVUS_USER=root
MILVUS_PASSWORD=your_password
```

### 3.2 验证连接

```bash
python -c "
from pymilvus import connections
connections.connect(host='121.43.142.46', port='19530', user='root', password='your_password')
print('[OK] Milvus 远程连接成功')
"
```

### 3.3 初始化 Collection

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

指定 Collection 名：

```bash
python -m scripts.init_milvus --collection my_collection
```

---

## 四、文档入库

### 4.1 准备文档

将待入库文档放入：

```
data/output/
```

**支持的格式：**

| 格式 | 说明 |
|------|------|
| `.md` | Markdown（推荐，MinerU 输出格式，解析质量最佳） |
| `.txt` | 纯文本 |
| `.pdf` | PDF（通过 unstructured 解析） |
| `.docx` | Word 文档（通过 unstructured 解析） |

> 对于 PDF / Word 等复杂格式，建议先用 MinerU 转为 `.md` 再入库，效果更好。

### 4.2 执行批量入库

```bash
# 入库 data/output/ 下所有支持格式文件（自动去重跳过已入库）
python -m scripts.ingest_docs

# 指定其他目录
python -m scripts.ingest_docs --dir /path/to/your/docs

# 指定部门和标签
python -m scripts.ingest_docs --dept research --tags research,public

# 强制重新入库（忽略去重）
python -m scripts.ingest_docs --force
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

> **首次启动说明**：BGE-M3 和 BGE-Reranker 模型会在**首次启动时自动触发下载**（共约 4GB），下载完成后缓存于 `models/` 目录，后续启动直接读取本地缓存，约 1 秒完成加载。

```bash
# 在项目根目录，虚拟环境已激活

# 推荐：生产/调试模式（模型只加载一次）
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 开发模式（代码变更自动重载，但模型会随 worker 重启而重新加载，增加等待）
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# 若 8000 端口被占用（Windows 常见，如 Cursor 占用），改用 8001
uvicorn api.main:app --host 0.0.0.0 --port 8001
# 同时修改 frontend/vite.config.ts 中 proxy target 为 http://localhost:8001
```

成功时日志输出：

```
INFO:     Uvicorn running on http://0.0.0.0:8000
[INFO] etl.embedder: BAAI/bge-m3 加载成功 (device=cuda)   # 有 NVIDIA GPU
[INFO] etl.embedder: BAAI/bge-m3 加载成功 (device=cpu)    # 无 GPU 或 macOS
INFO:     Application startup complete.
```

若看到 `FlagEmbedding: 不可用（将用零向量）`，说明模型未下载完整，参考下方「模型下载」章节手动下载。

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

## 五点五、模型下载（自动下载失败时手动执行）

若启动时出现 `FlagEmbedding 不可用` 或 `no file named pytorch_model.bin / model.safetensors`，需手动下载模型。

### 国内网络（关闭梯子，使用 hf-mirror.com 镜像）

```bash
# Linux / macOS
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=./models
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```

```powershell
# Windows PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HOME = ".\models"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```

### 海外网络（开启梯子，直连 HuggingFace 官方）

```bash
# Linux / macOS
export HF_HOME=./models
unset HF_ENDPOINT
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```

```powershell
# Windows PowerShell
$env:HF_HOME = ".\models"
Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```

> **提示**：下载支持断点续传，中断后重新执行同一命令即可继续。不要同时开梯子又设置国内镜像，会导致路由混乱。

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
| 1 | `source .venv/bin/activate`（Linux/macOS）<br>`.venv\Scripts\Activate.ps1`（Windows） | 激活虚拟环境 |
| 2 | `pip install -r requirements.txt` | 安装后端依赖 |
| 3 | 配置 `.env`（Milvus 地址 + API Key） | **无需本地 Docker**，使用远程 Milvus |
| 4 | `python -m scripts.init_milvus` | 初始化 Collection |
| 5 | `uvicorn api.main:app --host 0.0.0.0 --port 8000` | 启动后端（首次会自动下载模型） |
| 6 | `python -m scripts.ingest_docs` | 入库文档，需先放入 `data/output/` |
| 7 | `cd frontend && npm install && npm run dev` | 启动前端 |
| 8 | 浏览器访问 `http://localhost:3000` | 测试问答 |

> 步骤 5 首次执行时，模型下载可能需要 5～30 分钟（取决于网速），下载完成后日志出现 `Application startup complete.` 才可使用。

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

- 检查 `.env` 中 `MILVUS_HOST=121.43.142.46`、`MILVUS_PORT=19530` 是否正确
- 确认网络可达：`ping 121.43.142.46`（国内服务器，无需梯子）
- 检查 `MILVUS_USER` / `MILVUS_PASSWORD` 填写正确

### Q3: 检索结果为空

- 确认已将文档放入 `data/output/` 并执行入库：`python -m scripts.ingest_docs`
- 检查 `MILVUS_COLLECTION` 是否与 `init_milvus` 时一致
- 确认 bge-m3 模型已加载（日志中看到 `BAAI/bge-m3 加载成功`）

### Q4: 前端请求报 socket hang up

- 确认后端正在运行（`uvicorn` 进程存活）
- Windows 下 `localhost` 有时解析为 IPv6（`::1`），如果 8000 端口被其他进程（如 Cursor）占用，改用 `--port 8001` 并同步修改 `frontend/vite.config.ts` 中的 proxy target

### Q5: 模型加载失败：`no file named pytorch_model.bin / model.safetensors`

- 本地模型缓存不完整，参考「五点五、模型下载」章节手动下载
- 国内网络关闭梯子使用 `hf-mirror.com`；海外网络开启梯子直连官方，两者不要混用

### Q6: 模型每次查询都重新加载（日志反复出现"正在加载 reranker 模型"）

- 原因：使用了 `--reload` 模式，代码变更触发 worker 重启
- 调试 RAG 效果时改用不带 `--reload` 的命令，或用 `--reload-dir` 限制监听范围：
  ```bash
  uvicorn api.main:app --reload --reload-dir api --reload-dir agents --reload-dir retrieval --host 0.0.0.0 --port 8000
  ```

### Q7: pymilvus 或 FlagEmbedding 安装失败

- pymilvus 版本需与 Milvus 2.4+ 匹配：`pip install "pymilvus>=2.4.0"`
- FlagEmbedding 需要 torch：`pip install torch FlagEmbedding`

### Q8: FlagEmbedding 报 is_torch_fx_available 导入错误

- 项目已内置 `core/compat.py` 补丁，启动时自动应用，无需手动处理
- 若仍失败：`pip install "transformers>=4.40,<4.52" && pip install FlagEmbedding`

### Q9: GPU 未被使用（推理很慢）

- 验证：`python -c "import torch; print(torch.cuda.is_available())"`
- 若输出 `False` 且有 NVIDIA GPU，说明安装了 CPU 版 torch，重装：
  ```bash
  pip uninstall torch -y
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  ```
- macOS M 系列芯片会自动使用 MPS，无需 CUDA

### Q10: Windows PowerShell 执行命令报错

- PowerShell 不支持 `&&` 连接命令，改用 `;` 分隔，或分行执行
- 路径中含空格时用双引号包裹：`cd "D:\my projects\brain-rag"`
