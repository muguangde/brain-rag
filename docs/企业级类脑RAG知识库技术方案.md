1.1 总体架构
1.1架构层级
1. 接入层：多端适配（Web/App/API），第一期先简单用FastAPI + Streamlit实现。
2. Agent 编排层 (CrewAI)：意图识别、权限鉴权、知识检索、答案生成。
3. 数据处理层 (ETL)：解析、清洗、父子分片、向量化入库。
4. 记忆存储层 (Milvus)：Hot/Warm/Cold 逻辑分区，模拟类脑记忆分级。
5. 演化控制层：定时任务处理记忆迁移与热度更新。
整体流程如下：
[图片]

[用户提问]
    │
[CrewAI - Intent Agent] ──> (意图识别 & Query 改写: HyDE/Step-back)
    │
[CrewAI - Guard Agent] ──> (根据用户 ID 获取权限 Tags，构建 Milvus 过滤表达式)
    │
[Retrieval Agent (记忆检索) Milvus 检索逻辑]
    ├─ 1. 指定 Partition=["hot"] + expr(权限过滤) ──> 命中？(Score > 0.85) ──┐
    └─ 2. (若未命中) 指定 Partition=["warm"] + expr(权限过滤) ──────────────┤
         3. (若未命中) 指定 Partition=["cold"] + expr(权限过滤) ──────────────┤
                                                                         │
[Reranker 交叉评分] <────────────────────────────────────────────────────┘
    │
[Synthesis Agent LLM 生成回答 (带置信度与溯源)]
    │
[用户点赞/踩/访问记录] ──> [更新到向量数据库]
    │
    └────> [每日凌晨 2:00 Brain-Pulse 脚本]
              │
              └─> 根据活力值（通过热力学公式+点赞数加权计算）+使用频率 -> V_score ──> 触发 Partition 迁移 (Hot<->Warm<->Cold)

1.2模型选型
- Embedding：BGE-M3 为主，BGE-large-zh、m3-embedding 为备选
- Reranker：BGE-reranker-base/v2 为主，Cohere、CrossEncoder 为备选
- LLM：基于qwen模型，按场景区分（Query 增强用小模型，答案生成用大模型）。后期会根据客户的公司场景会有调整。

---
1.2 数据处理模块 (Data Processing Module)
该模块负责将原始文档转化为可供类脑检索的知识单元。
2.1 文档拆分策略：父子分片 (Parent-Child Strategy)
为了解决“检索粒度”与“上下文完整性”的矛盾，系统采用双层拆分：
- 子分片 (Child Chunk)：粒度小（如 200-300 tokens），用于精确向量匹配，提高检索召回率。
- 父分片 (Parent Chunk)：粒度大（如 1000-1500 tokens），包含完整的上下文语义，最终提供给 LLM 进行回答生成。
2.2 入库流水线
1. 多格式解析：使用 Unstructured 或 Doc2X 将 PDF、Word、Excel 统一转为 Markdown 格式（保留表格结构）。
2. 清洗预处理：去噪、处理特殊字符、统一编码。
3. 语义段落切分：基于 Markdown 标题树或递归字符切分（RecursiveCharacterTextSplitter）。
4. 分片关联：
  - 为每个父分片生成唯一的 parent_id。
  - 将父分片拆分为 N 个子分片，子分片记录 parent_id。
5. 混合向量化：
  - 模型：BGE-M3。
  - 存储：同时存储稠密向量（语义匹配）和稀疏向量（关键词匹配），实现混合检索（Hybrid Search）。
6. 初始打标：根据文档来源自动打上 access_tags（如“财务”、“薪资”）和 dept_id。

---
1.3 Milvus 存储架构设计 
Milvus向量数据库需要升级到2.4+ 版本。支持稀疏向量+稠密向量混合检索
系统通过逻辑分区（Partition）实现内存的差异化加载。
3.1 核心 Schema 定义

暂时无法在飞书文档外展示此内容

1. 引入混合检索（Hybrid Search）：同时存储稠密向量（Dense）和稀疏向量（Sparse），以兼顾语义理解和关键词精确匹配。
2. 细化逻辑分区策略：明确在一个 Collection 下通过 Partition 实现“级联检索（Waterfall Search）”，模拟人脑从“浅层意识”到“深层记忆”的搜索过程。

---
1.4 RAG检索
4.1 Embedding 模型选择
- 推荐： BGE-M3 (BAAI)。
- 理由： 它是目前中文企业级最强的模型，支持 多粒度（Multi-Granularity） 和 混合检索（Dense/Sparse/ColBERT）。对于财务这种专业术语极多的场景，BGE-M3 的稀疏向量检索（Sparse Vector）能有效解决关键词漏掉的问题。
4.2 Query 预处理策略 (Query Expansion)
在 CrewAI 的 Intent Agent 中加入（这里是一些通用的做法，需要根据使用情况后期调整）：
1. HyDE (Hypothetical Document Embeddings)：先让大模型生成一个“伪答案”，用伪答案去检索。这能解决用户提问太简略、语义不丰富的问题。
2. Step-Back Prompting：如果用户问“吕萌能看资金池吗”，Agent 先后退一步，将其转化为“集团财务人员的权限管理规范”，从高维语义进行检索。
3. 子问题拆解： 将一个复杂问题拆解成若干个子问题，并行去检索。
4.3 分区与级联检索策略
虽然所有数据物理上存在于同一个 Collection，但在逻辑上划分为三个 Partition。检索时，系统不再一上来就进行全量搜索，而是采用级联触发机制：
- hot (意识活跃区)：存放高频及新导入知识。加载至内存，使用最高性能索引（如 HNSW）。
- warm (边缘记忆区)：存放中频知识。加载至内存（或仅加载索引），性能次之。
- cold (深层记忆区)：存放历史档案。通常处于 released 状态（不占内存），检索时才按需触发磁盘 I/O。
1. 第一阶段：Hot 检索
  - 指定 partition_names=["hot"]。
  - 同时执行 dense_vector 和 sparse_vector 检索。
  - 熔断条件：如果 Top 1 结果的相似度评分超过 0.9（高置信度），直接返回，不再检索后续分区。
2. 第二阶段：Warm 检索
  - 若第一阶段未达到熔断阈值，则扩大范围：partition_names=["hot", "warm"]。
  - 通过 RRF (Reciprocal Rank Fusion) 算法对两组向量的结果进行混合重排。
  - 熔断条件：如果结果评分超过 0.7，停止检索。
3. 第三阶段：Cold 检索
  - 仅当用户勾选“检索历史档案”或前两阶段均无有效召回时，才调用 partition_names=["cold"]。
  - 该阶段检索延迟较高，模拟人脑“苦思冥想”的过程。

以上给的阈值均为假设，需要根据业务查询数据后期动态调整。

---
4.4“双路并行”检索策略：快思考与慢思考
为了兼顾“用户体验（秒回）”和“准确性（深挖记忆）”，我们设计如下流程：
A. 第一阶段：前台“快思考” (Hot Search)
1. 执行：Agent 如果在hot区查到了答案（评分超过0.9）。
2. 生成：立即将结果送入 LLM 生成初步答案。
3. 返回：将答案渲染给用户，此时总响应时间（Takt Time）控制在 1-2 秒。
B. 第二阶段：后台“深度联想” (Cold Deep Search)（本期不一定做，但需要在后期类脑系统中完善）
在返回 Hot 答案的同时，系统开启一个异步多线程任务（Background Worker）：
1. 扫描：对 warm 和 cold 分区执行同样的向量检索。
2. 置信度对比：
  - 比较后台检索出的结果与前台结果的相似度评分（Score）。
  - 触发置信度调整：如果 Cold 区某个 Chunk 的 Score 显著高于 Hot 区（例如高出 20%），说明发生了“知识错位”。
3. 处理方案：
  - 静默标记：会执行置信度算法，重新更新向量数据库中的置信度数据，通过定时任务更新 Milvus 内部的统计字段并执行“逻辑迁移”。

---
1.5 基于 CrewAI 的类脑检索流程
5.1 Agent 编排逻辑
1. Intent Agent (意图专家)：
  - 执行 Query Expansion (查询增强)：通过 子问题拆解，HyDE等方式做query增强。
  - 识别领域：判断是通用财务问题还是特定敏感数据请求。
2. Guard Agent (权限卫士)：
  - 第一层：粗粒度拦截（基于 Milvus 标量过滤）
    - 在构造检索请求时，Guard Agent 根据用户信息生成 expr 表达式。
      - 策略：基于“最小权限原则”，只放行用户部门和基础职能相关的标签。
      - 逻辑：expr = "dept_id == '102' AND access_tags intersect ['public', 'general_finance']"
      - 目的：确保检索结果不会出现完全无关的部门秘密，优化检索性能。
  -  第二层：精细化校验（检索后双重核对）
    - 在 Milvus 返回 Top-K 个 Chunk 后，Guard Agent 并不直接将其送入 LLM，而是执行以下逻辑：
暂时无法在飞书文档外展示此内容
  - 第一期可不用设计复杂的权限匹配+兜底逻辑，当匹配到权限不一致时，直接回答涉及到敏感权限，暂时无法提供答案等方式。
3. Retrieval Agent (记忆检索)：
  - 级联搜索：先搜 Hot 分区，若 Score > 阈值则停止；否则依次检索 Warm。
  - 父子回溯：根据检索到的子分片 parent_id，提取 parent_content 作为 Prompt 上下文。
4. Synthesis Agent (总结专家)：
  - 结合检索到的父分片内容与用户问题，生成最终答案，并附带置信度和引用来源。

---
1.6 数据演化模块 (Maintenance Module)

6.1 实时更新：访问频次 (+1)
- 操作：每次 RAG 检索命中后，直接在业务代码里调用 Milvus 的 upsert 操作。
- 行为：将该 chunk_id 的 visit_count 加 1。由于是标量更新，Milvus 处理效率较高。
6.2 前端闭环：点赞与点踩
- 操作：用户在页面点击赞/踩。
- 行为：后端接收到请求，直接更新 Milvus 中对应 chunk_id 的 like_count。
6.3 凌晨迁移任务 (The Nightly Consolidation)
每天凌晨（如 2:00），系统遍历全量数据执行“记忆重组”：
1. 重算分数：根据公式（访问频次、点赞、时间衰减）更新所有数据的 vitality_score。
2. 跨分区迁移：
  - 升级 (Promote)：将 warm/cold 中 vitality_score 排名进入前 10% 的数据，从原分区 delete 并 insert 到 hot 分区。
  - 降级 (Demote)：将 hot 中分值滑落的数据，移动至 warm 或 cold。
3. 内存同步：
  - 完成数据移动后，调用一次 collection.flush()。
  - 确保 Hot/Warm 分区依然处于 load 状态，更新后的数据立即可见。

---

1.7 系统追踪与溯源日志模块 (Observability & Traceability)
由于 CrewAI 内部 Agent 的思考过程（CoT）默认是黑盒，我们需要构建一个结构化的日志追踪系统，用于排查幻觉（Hallucination）和定位流程瓶颈。
7.1 全链路追踪设计 (Trace ID)
为每一次用户提问生成唯一的 Trace_ID，记录以下生命周期：
1. Intent Log：意图识别 Agent 将原始问题改写成了哪些 Query（HyDE 生成了什么）。
2. Guard Log (Pre)：鉴权 Agent 提取了用户哪些标签，生成的 Milvus 过滤表达式是什么。
3. Retrieval Log：
  - Milvus 返回了哪些原始 Chunk ID 和 Score。
  - 排查关键点：记录分属 Hot/Warm/Cold 的召回比例。
4. Guard Log (Post)：记录哪些 Chunk 因为敏感度或二次校验被剔除（剔除原因：Level 不匹配/标签冲突）。
5. Synthesis Log：喂给 LLM 的最终 Prompt 模板，以及 LLM 思考的中间步骤。
7.2 幻觉排查仪表盘 (Debugger)
在日志库中存储“上下文相似度比对”：
- 语义偏移度：计算 LLM 最终答案向量与检索到的 Context 向量的相似度。
- 归因分析：如果相似度低于阈值，标记为“潜在幻觉”，并在日志中高亮显示。

1.8 前端构建与管理后台 (Streamlit 实现) 
使用 Streamlit 快速搭建演示原型，分为“知识交互端”和“智能管理后台”。
8.1 模块一：知识问答交互 (User Interface)
- 流式输出
- 溯源卡片：在答案下方展示引用的 Chunk 来源。
  - 显示内容：所属部门、活跃分、所处分区（Hot/Warm/Cold）。
- 反馈闭环：每条答案配有 👍（点赞）和 👎（点踩）按钮。
  - 触发行为：点击后直接调用 upsert 修改 Milvus 中对应分片的 like_count。
8.2 模块二：仪表盘管理 (Admin Dashboard)
这是系统的“大脑中控台”，管理员可实时监控和干预：
A. 分区状态监控 (Visualizing Memory)
- 分布饼图：展示当前 Hot、Warm、Cold 三个分区的数据占比（节点数/向量数）。
- 热力图：展示活跃度分值最高的前 20 条知识，显示其访问频次和点赞曲线。
B. 数据资产清单 (Data Table)
- 实时表格：直接从 Milvus 刷出数据。
- 展示字段：chunk_id、content（脱敏预览）、visit_count、like_count、vitality_score、access_tags。
- 搜索与过滤：管理员可以按标签（如：财务）或部门（dept_id）筛选知识。
C. 管理员手动干预 (Manual Intervention)
这是针对冷门知识或紧急预热知识的“绿色通道”：
- 强制移动 (Manual Move)：
  - 管理员可在界面勾选某个在 Cold 区的分片，点击“强制唤醒 (Push to Hot)”。
  - 后台逻辑：系统立即执行 delete(cold_part) -> insert(hot_part)。
- 权重调整：手动修改特定 Chunk 的初始置信度分数。

---
9、关键模块伪代码
9.1 数据处理模块 (ETL Pipeline)
# ========== 数据处理流水线伪代码 ==========

def etl_pipeline(raw_doc_path: str, access_tags: List[str], dept_id: str) -> None:
    """文档入库流水线"""
    
    # Step 1: 多格式解析 -> Markdown
    raw_text = parse_to_markdown(raw_doc_path)  # Unstructured / Doc2X
    
    # Step 2: 清洗
    cleaned = clean_text(raw_text)  # 去噪、编码统一
    
    # Step 3: 语义段落切分 (基于标题树或 RecursiveCharacterTextSplitter)
    parent_chunks = split_by_semantic(cleaned, chunk_size=1200, overlap=100)
    
    for parent in parent_chunks:
        parent_id = generate_uuid()
        
        # Step 4: 父分片拆子分片
        child_chunks = split_children(parent.content, chunk_size=250, overlap=30)
        
        for child in child_chunks:
            # Step 5: 混合向量化 (BGE-M3)
            dense_vec = bge_m3.encode_dense(child.content)
            sparse_vec = bge_m3.encode_sparse(child.content)  # 2.4+ 或双 Collection
            
            # Step 6: 构建 Milvus 实体
            entity = {
                "chunk_id": generate_uuid(),
                "parent_id": parent_id,
                "content": child.content,
                "parent_content": parent.content,
                "dense_vector": dense_vec,
                "sparse_vector": sparse_vec,
                "access_tags": access_tags,
                "dept_id": dept_id,
                "visit_count": 0,
                "like_count": 0,
                "vitality_score": 0.5,
                "partition": "warm"  # 新数据默认 warm
            }
            
            # Step 7: 写入对应分区
            milvus_collection.insert([entity], partition_name=entity["partition"])

---
9.2 级联检索模块 (Cascade Retrieval)
# ========== 级联检索伪代码 ==========

def cascade_search(query: str, expr: str, top_k: int = 10) -> List[ChunkResult]:
    """Hot -> Warm -> Cold 级联检索"""
    
    query_dense = bge_m3.encode_dense(query)
    query_sparse = bge_m3.encode_sparse(query)
    
    all_results = []
    
    # 第一阶段: Hot
    hot_results = milvus.search(
        partition_names=["hot"],
        data=[query_dense],
        expr=expr,
        limit=top_k,
        anns_field="dense_vector"
    )
    all_results.extend(hot_results)
    
    if hot_results and hot_results[0].score > 0.9:
        return rerank_and_filter(all_results, top_k)  # 熔断
    
    # 第二阶段: Warm
    warm_results = milvus.search(
        partition_names=["warm"],
        data=[query_dense],
        expr=expr,
        limit=top_k,
        anns_field="dense_vector"
    )
    all_results.extend(warm_results)
    
    # RRF 融合 (若有 Dense+Sparse 双路)
    fused = rrf_fusion(all_results, k=60)
    
    if fused[0].score > 0.7:
        return rerank_and_filter(fused, top_k)  # 熔断
    
    # 第三阶段: Cold (需先 load 分区)
    collection.load(partition_names=["cold"])
    cold_results = milvus.search(
        partition_names=["cold"],
        data=[query_dense],
        expr=expr,
        limit=top_k,
        anns_field="dense_vector"
    )
    all_results.extend(cold_results)
    
    return rerank_and_filter(rrf_fusion(all_results, k=60), top_k)


def parent_context_expand(child_results: List) -> List[ParentChunk]:
    """根据子分片 parent_id 回溯父分片内容"""
    parent_ids = [r.parent_id for r in child_results]
    parents = milvus.query(expr=f"parent_id in {parent_ids}")
    return build_context(parents)  # 去重、排序后供 LLM

---
9.3 演化控制模块 (Brain-Pulse 迁移任务)
# ========== 凌晨迁移任务伪代码 ==========

def brain_pulse_nightly_task():
    """每日 2:00 执行记忆重组"""
    
    # Step 1: 全量重算 vitality_score
    chunks = milvus.query(expr="chunk_id != ''")  # 分批 query
    for batch in batches(chunks, size=1000):
        for c in batch:
            c.vitality_score = compute_vitality(
                visit_count=c.visit_count,
                like_count=c.like_count,
                created_at=c.created_at,
                decay_factor=0.95
            )
    
    # Step 2: 按分区统计排序，确定迁移名单
    hot_chunks = query_partition("hot")
    warm_chunks = query_partition("warm")
    cold_chunks = query_partition("cold")
    
    promote_to_hot = get_top_percentile(warm_chunks + cold_chunks, p=0.1)
    demote_from_hot = get_bottom_percentile(hot_chunks, p=0.2)
    
    # Step 3: 迁移 - 先查再删再插
    for chunk in promote_to_hot:
        entity = milvus.query(expr=f"chunk_id == '{chunk.id}'")[0]
        milvus.delete(expr=f"chunk_id == '{chunk.id}'", partition=chunk.partition)
        entity["partition"] = "hot"
        milvus.insert([entity], partition_name="hot")
    
    for chunk in demote_from_hot:
        entity = milvus.query(expr=f"chunk_id == '{chunk.id}'")[0]
        milvus.delete(expr=f"chunk_id == '{chunk.id}'", partition="hot")
        entity["partition"] = "warm"  # 或按分数分 cold
        milvus.insert([entity], partition_name=entity["partition"])
    
    # Step 4: Flush + Load 确保可见
    collection.flush()
    collection.load(partition_names=["hot", "warm"])

---
9.4 CrewAI Agent 编排伪代码
# ========== Agent 编排伪代码 ==========

from crewai import Agent, Task, Crew

# Intent Agent - Query 增强
intent_agent = Agent(
    role="意图识别专家",
    goal="将用户问题改写为可检索的高质量 Query",
    backstory="擅长 HyDE、Step-back 等查询增强技术",
    tools=[hyde_tool, stepback_tool]
)

# Guard Agent - 权限过滤
guard_agent = Agent(
    role="权限卫士",
    goal="根据用户信息生成 Milvus expr 过滤表达式",
    backstory="遵循最小权限原则",
    tools=[get_user_tags_tool, build_expr_tool]
)

# 自定义 RAG Tool (供 Retrieval 使用)
@tool("BrainMemorySearch")
def brain_memory_search(query: str, user_id: str) -> str:
    expr = guard_agent.build_expr(user_id)
    results = cascade_search(query, expr=expr)
    parent_context = parent_context_expand(results)
    return json.dumps({"chunks": parent_context, "scores": [...]})

# Synthesis Agent
synthesis_agent = Agent(
    role="总结专家",
    goal="基于检索结果生成带置信度与溯源的答案",
    backstory="严谨、可追溯",
    tools=[brain_memory_search]
)

# 编排流程 (顺序执行)
def orchestrate(user_query: str, user_id: str) -> str:
    trace_id = generate_trace_id()
    
    # Task 1: 意图识别
    intent_task = Task(description=f"改写: {user_query}", agent=intent_agent)
    enhanced_query = crew.run(intent_task)
    
    # Task 2: 检索 + 生成 (Synthesis 内部调用 brain_memory_search)
    synth_task = Task(
        description=f"基于检索生成答案: {enhanced_query}",
        agent=synthesis_agent,
        context=[intent_task]
    )
    answer = crew.run(synth_task)
    
    log_trace(trace_id, intent=intent_task, retrieval=..., synthesis=...)
    return answer

---
9.5 Milvus Schema 参考 
# ========== Collection Schema 参考定义 ==========

from pymilvus import CollectionSchema, FieldSchema, DataType

fields = [
    FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
    FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=64),
    FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
    FieldSchema(name="parent_content", dtype=DataType.VARCHAR, max_length=65535),
    FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=1024),   # BGE-M3 dim
    FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),      # 2.4+
    FieldSchema(name="access_tags", dtype=DataType.ARRAY, element_type=DataType.VARCHAR),
    FieldSchema(name="dept_id", dtype=DataType.VARCHAR, max_length=32),
    FieldSchema(name="visit_count", dtype=DataType.INT64, default_value=0),
    FieldSchema(name="like_count", dtype=DataType.INT64, default_value=0),
    FieldSchema(name="vitality_score", dtype=DataType.FLOAT, default_value=0.5),
]

schema = CollectionSchema(fields=fields, description="Brain-like RAG Collection")
collection = Collection(name="brain_rag", schema=schema)

# 创建分区
collection.create_partition("hot")
collection.create_partition("warm")
collection.create_partition("cold")

10. 后期迭代方向
10.1 权限更细化 + 敏感词校验
对无权限 Chunk 做敏感词脱敏，支持按等级部分透出。
10.2 横向跨部门 Agent 查询
从财务查询agent横向扩展到公司全部门agent，实现公司全域查询管控
10.3 Hot/Warm 与 Redis 结合
多级检索：Redis -> Milvus -> MySql