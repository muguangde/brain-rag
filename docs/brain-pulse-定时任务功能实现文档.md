# Brain-Pulse 夜间定时迁移任务 —— 功能实现文档

> 版本：v2.0 | 更新日期：2026-04-01

---

## 一、功能概述

Brain-Pulse 是企业级类脑 RAG 知识库的**夜间记忆重组机制**。它模拟人脑的"睡眠整理"过程：每天定时对所有知识 chunk 重新评估活力值（vitality_score），并根据评估结果在 Hot / Warm / Cold 三个物理分区之间迁移，使高频使用的知识始终处于快速检索通道，长期不用的知识自动归档。

### 核心目标

- 高频知识常驻 Hot 分区，检索延迟最低
- 中等活跃知识留在 Warm 分区，按需检索
- 过期/无人问津的知识沉降到 Cold 分区，节省资源
- 全过程自动化，无需人工干预

---

## 二、夜间迁移任务全流程图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Brain-Pulse 夜间迁移任务全流程                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 第零阶段：数据拉取                                                │    │
│  │                                                                   │    │
│  │  all_chunks(children_only=True)                                   │    │
│  │  → 只拉取子 chunk（父 chunk 不参与检索/反馈/迁移）                   │    │
│  │  → 记录迁移前分区快照                                              │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                              ↓                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 第一阶段：Vitality Score 重算                                     │    │
│  │                                                                   │    │
│  │  对每个子 chunk 执行:                                              │    │
│  │    vitality = base_score × time_decay                              │    │
│  │              + (1 - base_score) × formula_score                    │    │
│  │                                                                   │    │
│  │  其中:                                                            │    │
│  │    time_decay    = 0.99 ^ days_elapsed                            │    │
│  │    order_proxy   = 1.0×log1p(visits) + 3.0×log1p(likes)          │    │
│  │                    - 2.0×log1p(dislikes)                          │    │
│  │    formula_score = 1 - exp(-T × order_proxy × time_decay / 8.0)  │    │
│  │                                                                   │    │
│  │  → 批量 upsert_scalar 写回 Milvus → flush                        │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                              ↓                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 第二阶段：分区迁移决策（绝对分数门槛制）                            │    │
│  │                                                                   │    │
│  │  ┌─────────────────────────────────────────────────────────┐      │    │
│  │  │ 晋升 (PROMOTE)                                          │      │    │
│  │  │ 条件: warm/cold 中 score >= 0.60                        │      │    │
│  │  │ 目标: → HOT                                             │      │    │
│  │  └─────────────────────────────────────────────────────────┘      │    │
│  │  ┌─────────────────────────────────────────────────────────┐      │    │
│  │  │ 降级 (DEMOTE)                                           │      │    │
│  │  │ 条件: hot 中 score < 0.40                               │      │    │
│  │  │ 目标: score < 0.15 → COLD, 否则 → WARM                 │      │    │
│  │  └─────────────────────────────────────────────────────────┘      │    │
│  │  ┌─────────────────────────────────────────────────────────┐      │    │
│  │  │ 沉降 (SINK)                                             │      │    │
│  │  │ 条件: warm 中 score < 0.15                              │      │    │
│  │  │ 目标: → COLD                                            │      │    │
│  │  └─────────────────────────────────────────────────────────┘      │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                              ↓                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 第三阶段：批量物理迁移 (migrate_batch)                            │    │
│  │                                                                   │    │
│  │  1. 一次性 query 所有待迁移 chunk 的完整行（含向量）               │    │
│  │  2. 按源分区分组 → 批量 delete                                    │    │
│  │  3. flush（确保 delete 落盘，防主键冲突）                          │    │
│  │  4. 按目标分区分组 → 批量 insert                                  │    │
│  │  5. flush                                                         │    │
│  │                                                                   │    │
│  │  → 不论迁移多少条，只做 2 次 flush                                │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                              ↓                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 第四阶段：收尾                                                    │    │
│  │                                                                   │    │
│  │  → load hot/warm 分区到内存                                       │    │
│  │  → 记录迁移后分区快照                                              │    │
│  │  → 输出 MigrationReport 到 logs/brain_pulse.log                   │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 三、分区迁移阈值与流转规则

### 3.1 分数-分区映射

```
0.00 ─────── 0.15 ─────── 0.40 ─────── 0.60 ─────── 1.00
  │   COLD    │    WARM    │   缓冲区   │    HOT     │
  │  (归档)   │ (正常存储) │ (维持现状) │ (快速检索) │
```

### 3.2 迁移规则一览

| 规则 | 来源分区 | 条件 | 目标分区 | 日志标记 |
|------|----------|------|----------|----------|
| 晋升 | warm / cold | `score >= 0.60` | **hot** | `↑ PROMOTE` |
| 降级 | hot | `score < 0.40` 且 `score >= 0.15` | **warm** | `↓ DEMOTE` |
| 直降 | hot | `score < 0.15` | **cold** | `↓ DEMOTE` |
| 沉降 | warm | `score < 0.15` | **cold** | `↓ SINK` |
| 不变 | 任意 | 不满足上述条件 | 保持原分区 | （无日志） |

### 3.3 缓冲区设计

`promote_threshold(0.60)` 和 `demote_threshold(0.40)` 之间有 **0.20** 的缓冲区。这意味着一个 chunk 晋升到 hot 后，分数需要下降超过 0.20 才会被踢出，避免边界抖动。

### 3.4 完整流转闭环

```
                    score >= 0.60
            ┌────────────────────────────┐
            │                            ▼
         ┌──────┐                    ┌──────┐
         │ WARM │◄───────────────────│ HOT  │
         │      │   score < 0.40     │      │
         │      │   && >= 0.15       │      │
         └──┬───┘                    └──┬───┘
            │                            │
score < 0.15│                            │ score < 0.15
            │                            │
            ▼          score >= 0.60     ▼
         ┌──────┐  ─────────────────► ┌──────┐
         │ COLD │                     │ HOT  │
         │      │  （复活：被重新访问后） │      │
         └──────┘                     └──────┘

入库默认 → WARM
```

---

## 四、Vitality Score 计算公式

### 4.1 核心公式

```python
vitality = base_score × time_decay + (1.0 - base_score) × formula_score
```

其中：

| 变量 | 公式 | 说明 |
|------|------|------|
| `time_decay` | `decay_factor ^ days_elapsed` | 时间衰减因子 |
| `order_proxy` | `w_visit × log1p(visits) + w_like × log1p(likes) - w_dislike × log1p(dislikes)` | 活跃度代理值 |
| `formula_score` | `1 - exp(-T × order_proxy × time_decay / normalization_scale)` | 归一化活跃分 |

### 4.2 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `base_score` | 0.30 | 零活跃 chunk 的初始底分 |
| `decay_factor` | 0.99 | 每日衰减因子，半衰期 ≈ 69 天 |
| `T` | 1.0 | 系统温度（查询活跃压力） |
| `w_visit` | 1.0 | 访问次数权重 |
| `w_like` | 3.0 | 点赞权重 |
| `w_dislike` | 2.0 | 点踩惩罚权重 |
| `normalization_scale` | 8.0 | 归一化尺度，使 visits≈1000, likes≈50 时得分 ≈ 0.90 |
| `promote_threshold` | 0.60 | 晋升到 hot 的最低分数 |
| `demote_threshold` | 0.40 | 跌破此分数踢出 hot |
| `cold_cutoff` | 0.15 | 低于此分数直接进 cold |

### 4.3 公式改造原因

#### 问题 1：分数倒挂

旧版公式对零活跃 chunk 有特判 `return initial_vitality = 0.50`，导致：
- `visits=0`（从未被搜到）→ 分数 **0.50**
- `visits=1`（被搜到 1 次）→ 公式得分 **0.08**
- `visits=5`（被搜到 5 次）→ 公式得分 **0.20**

**被搜到过的 chunk 反而比从未被搜到的分数低**，且零活跃 chunk 永不衰减。

#### 问题 2：衰减太快

旧版 `decay_factor = 0.95`，半衰期仅 13.5 天，300 天前即使有 visits=666, likes=77 的高活跃 chunk，衰减系数为 `0.95^310 ≈ 10⁻⁷`，分数直接归零。

#### 修复方案

1. 去掉 `initial_vitality` 特判，改为 `base_score(0.30) × time_decay` 混合公式
2. `decay_factor` 从 `0.95` 调整为 `0.99`（半衰期从 13.5 天提升到 69 天）

修复后效果对比：

| 场景 | 旧版分数 | 新版分数 |
|------|----------|----------|
| visits=0, days=0 | 0.50 | **0.30** |
| visits=1, days=0 | 0.08 | **0.36** |
| visits=5, days=0 | 0.20 | **0.44** |
| visits=50, likes=5, days=0 | 0.69 | **0.78** |
| visits=0, days=30 | 0.50（永不衰减） | **0.22** |
| visits=0, days=90 | 0.50 | **0.12** → 自动进 cold |
| visits=666, likes=77, days=310 | **0.00**（归零） | **0.08** |
| visits=1000, likes=50, days=0 | 0.90 | **0.93** |

### 4.4 衰减因子对比

| decay_factor | 半衰期 | 衰减到 1% | 衰减到 ≈0 |
|---|---|---|---|
| 0.95（旧） | 13.5 天 | 90 天 | 180 天 |
| **0.99（新）** | **69 天** | **458 天** | **916 天** |

---

## 五、迁移策略改造

### 5.1 旧版：固定比例制

- promote: 取 non-hot 中 top 10%，`max(1, ...)` 保证每晚至少晋升 1 个
- demote: 取 hot 中 bottom 20%，`max(1, ...)` 保证每晚至少降级 1 个
- 无 warm → cold 沉降机制

**问题**：
- 比例不对称导致 hot 池膨胀
- `max(1,...)` 在无优质 chunk 时强制迁移（无意义抖动）
- warm 中的"僵尸 chunk"永远不会进 cold

### 5.2 新版：绝对分数门槛制

- promote: `score >= 0.60` 全部晋升（可以是 0 条）
- demote: hot 中 `score < 0.40` 全部降级（可以是 0 条）
- **sink（新增）**: warm 中 `score < 0.15` 沉降到 cold

**优势**：
- 无强制迁移，如果所有 chunk 分数都合理则不做任何迁移
- warm → cold 闭环，长期不活跃 chunk 自动归档
- 缓冲区（0.40~0.60）避免边界抖动

---

## 六、迁移粒度：仅子 Chunk 参与

### 6.1 背景

系统采用 parent/child 双层分块：
- **子 chunk**：参与向量检索、接收用户反馈（点赞/点踩/访问计数）
- **父 chunk**：仅作为上下文提供者，不参与检索，不接收反馈

因此父 chunk 的 visits/likes 永远为 0，参与迁移计算是无意义的开销。

### 6.2 改造内容

| 改动 | 说明 |
|------|------|
| `Chunk` 模型新增 `is_parent` 字段 | 区分父/子 chunk |
| `all_chunks(children_only=True)` | brain_pulse 只拉取子 chunk |
| 第一阶段只对子 chunk 重算分数 | 父 chunk 不参与计算 |
| 第二阶段只对子 chunk 做迁移决策 | 父 chunk 不参与迁移 |
| Admin 仪表盘只展示子 chunk | 父 chunk 活跃数据为 0，展示无意义 |

---

## 七、批量迁移性能优化

### 7.1 旧版：逐条迁移

每条 chunk 需要：`query → find_partition → delete → flush → insert`

76 次迁移 × 每次 ~11 秒（主要是 flush）= **836 秒（14 分钟）**

### 7.2 新版：migrate_batch

```
1. 一次性 query 所有待迁移 chunk（含向量）
2. 按源分区分组 → 批量 delete
3. 一次 flush（确保 delete 落盘）
4. 按目标分区分组 → 批量 insert
5. 一次 flush
```

不论迁移多少条，只做 **2 次 flush**。

### 7.3 性能对比

| 指标 | 逐条迁移 | 批量迁移 |
|------|---------|---------|
| 76 条迁移耗时 | 836 秒 | **~22 秒** |
| flush 次数 | 76 次 | **2 次** |
| 全 collection 总耗时 | 865 秒 | **44 秒** |
| 提速 | — | **~20 倍** |

### 7.4 flush 的作用

Milvus 的 delete 是 WAL（Write-Ahead Log）模式，未 flush 时 delete 只在 WAL 中标记但未物理生效。如果在同一 WAL segment 中对同一主键先 delete 再 insert，compaction 阶段会因主键冲突将 insert 丢弃，导致**迁移静默失败**（chunk 从原分区消失但没出现在目标分区）。因此 delete 和 insert 之间必须有一次 flush。

---

## 八、定时调度方案

### 8.1 scheduler.py

```python
# 立即执行一次
BRAIN_PULSE_USE_MOCK=0 .venv/bin/python scheduler.py

# 启动 APScheduler 进程内定时（默认每天 02:00）
BRAIN_PULSE_USE_MOCK=0 .venv/bin/python scheduler.py --schedule
```

### 8.2 后台常驻（SSH 断开后继续）

```bash
nohup env BRAIN_PULSE_USE_MOCK=0 .venv/bin/python -c \
  "from scheduler import schedule_daily; schedule_daily(2, 0)" \
  > logs/scheduler.daemon.log 2>&1 &
```

停止：
```bash
pkill -f "from scheduler import schedule_daily"
```

### 8.3 crontab（推荐）

```bash
crontab -e
# 添加：
0 2 * * * cd /opt/project/brain-rag && BRAIN_PULSE_USE_MOCK=0 /opt/project/brain-rag/.venv/bin/python scheduler.py >> /opt/project/brain-rag/logs/cron_brain_pulse.log 2>&1
```

---

## 九、日志体系

所有迁移明细写入 `logs/brain_pulse.log`，包含：

| 内容 | 示例 |
|------|------|
| 迁移前分区快照 | `hot=8 warm=391 cold=7` |
| 每条 chunk 的详细数据 | `chunk_id score visits likes last_active content` |
| 分数统计 | `min=0.0180 max=0.9380 avg=0.3361 median=0.2941` |
| 迁移决策 | `to_promote=8 to_demote=1 to_sink=0` |
| 每条迁移明细 | `↑ PROMOTE 00c56cbe warm→hot score=0.9380 visits=888` |
| 迁移后分区快照 | `hot=49 warm=1093 cold=15` |
| MigrationReport 汇总 | `promoted=8 demoted_to_cold=1 sunk_to_cold=0 耗时=44.08s` |

---

## 十、真实迁移日志验证

以下为 2026-04-01 16:10 在 `brain_rag_test_v2` collection（406 个子 chunk）上的真实执行结果。

### 10.1 迁移前状态

```
迁移前分区统计: hot=8  warm=391  cold=7  total_children=406
```

### 10.2 第一阶段：分数重算

```
第一阶段: vitality_score 重算完成 (406 chunks, 10.9s)
  score 统计: min=0.0180  max=0.9380  avg=0.3361  median=0.2941
```

### 10.3 第二阶段：迁移决策

```
第二阶段: 迁移决策 (绝对门槛制)
  promote_threshold=0.6000  demote_threshold=0.4000  cold_cutoff=0.1500
  hot=8  warm=391  cold=7  to_promote=8  to_demote=1  to_sink=0
```

### 10.4 迁移明细

**晋升 8 条（warm/cold → hot）：**

| chunk_id | 来源 | 分数 | visits | likes | 内容摘要 |
|----------|------|------|--------|-------|----------|
| 00c56cbe | warm→hot | 0.9380 | 888 | 99 | 培训申请 |
| 41a25f8d | warm→hot | 0.9131 | 600 | 35 | 审批流程 |
| 455d0125 | warm→hot | 0.6780 | 55 | 3 | 应急响应 |
| 4c83fbc4 | warm→hot | 0.6595 | 50 | 3 | 考勤制度 |
| 4f439ad2 | warm→hot | 0.6410 | 45 | 3 | 供应商评估标准 |
| 50ef95f5 | warm→hot | 0.6224 | 40 | 3 | 设备申领 |
| 530b49fb | warm→hot | 0.6036 | 35 | 3 | 合同类型特殊规定 |
| b10f619d | cold→hot | 0.7233 | 99999 | 88888 | 设备维修（测试高活跃数据） |

**降级 1 条（hot → cold）：**

| chunk_id | 来源 | 分数 | visits | likes | 内容摘要 |
|----------|------|------|--------|-------|----------|
| 3ee513ba | hot→cold | 0.0491 | 3 | 0 | 考核周期（180 天无活跃 + 差评） |

**沉降 0 条**：所有 warm chunk 分数均 ≥ 0.15，无需沉降。

### 10.5 迁移后状态

```
迁移后分区统计: hot=49  warm=1093  cold=15
```

### 10.6 MigrationReport

```
score_updated   = 406
promoted        = 8   (non-hot → hot)
demoted_to_warm = 0   (hot → warm)
demoted_to_cold = 1   (hot → cold)
sunk_to_cold    = 0   (warm → cold)
总耗时          = 44.08s
```

### 10.7 结论

1. **分数计算正确**：高活跃 chunk（visits=888, likes=99）得分 0.9380，零活跃 chunk 得分 0.2941，无倒挂
2. **晋升逻辑正确**：8 条 `score >= 0.60` 的 chunk 全部晋升到 hot，包括 1 条从 cold 复活
3. **降级逻辑正确**：1 条 `score = 0.0491 < 0.15` 的 chunk 从 hot 直降到 cold
4. **缓冲区生效**：hot 中 `score = 0.40~0.60` 的 chunk 未被降级，避免了抖动
5. **批量迁移高效**：9 条迁移（8 promote + 1 demote），2 次 flush，第二阶段仅 21.6 秒
6. **全流程耗时**：406 个子 chunk，总计 44.08 秒（优化前同规模需 865 秒）

---

## 十一、涉及文件清单

| 文件 | 改动说明 |
|------|----------|
| `core/vitality.py` | 算分公式：去掉 initial_vitality 特判，改为 base_score × decay 混合公式 |
| `core/config.py` | 参数：删除旧参数，新增 base_score / promote_threshold / demote_threshold；decay_factor 0.95→0.99 |
| `core/models.py` | Chunk 加 is_parent 字段；MigrationReport 加 sunk_to_cold 字段 |
| `evolve/brain_pulse.py` | 迁移策略：绝对门槛制 + warm→cold 沉降 + 批量迁移 + 仅子 chunk |
| `store/milvus_store.py` | 新增 migrate_batch（批量 delete-flush-insert-flush）；upsert_scalar 指定 partition_name |
| `store/mock_store.py` | 同步新增 migrate_batch；all_chunks 支持 children_only |
| `evolve/realtime_updater.py` | 删除父 chunk 连带迁移逻辑 |
| `api/routes/admin.py` | 仪表盘只展示子 chunk；返回 last_active_ts；_default 分区归并到 warm |
| `frontend/src/pages/Admin.tsx` | 新增"上次使用"列；服务端分页；分区筛选 |
| `scheduler.py` | APScheduler 定时调度入口；修复 use_mock 环境变量读取 |
| `scripts/test_brain_pulse_e2e.py` | E2E 测试脚本：ingest / run / clean 三阶段；适配批量迁移 |
| `requirements.txt` | 新增 APScheduler>=3.10.0 |
| `uninstall-native.sh` | 新增端口残留进程自动清理（3000/8000） |

---

## 十二、后续 TODO

### TODO-1：Redis 缓存层——实时反馈写入与夜间批量同步

**现状问题**：

当前每次用户点赞/点踩/访问，`realtime_updater` 直接调用 `upsert_scalar` 写 Milvus。每次 upsert 需要先 query 完整行（含向量）→ 修改标量 → 写回，单次耗时数百毫秒，高并发下会成为瓶颈。且 Milvus 并非为高频小写入设计，频繁 upsert 会导致 WAL 膨胀和 compaction 压力。

**改造方案**：

```
用户反馈 → Redis HINCRBY（毫秒级）→ 立即返回
                    ↓
           夜间任务启动时
                    ↓
      HSCAN 读取 Redis 中所有增量 → 合并到 Milvus → 清除 Redis 已消费 key
```

具体设计：

| 组件 | 说明 |
|------|------|
| Redis Hash Key | `chunk:feedback:{chunk_id}` |
| Hash Fields | `delta_visits`, `delta_likes`, `delta_dislikes`, `last_active_ts` |
| 写入时机 | 用户每次点赞/点踩/访问，`HINCRBY` 对应字段 |
| 读取时机 | 夜间任务第一阶段开始前，`HSCAN` 遍历所有 `chunk:feedback:*` |
| 合并逻辑 | `new_visits = milvus.visit_count + redis.delta_visits` |
| 清除时机 | 合并写入 Milvus 并 flush 成功后，`DEL` 对应 Redis key |
| 降级策略 | Redis 不可用时 fallback 到直写 Milvus（当前逻辑），保证可用性 |

**收益**：
- 实时反馈响应从 ~500ms 降到 <1ms
- Milvus 写入从每日数百次零散 upsert 变成夜间一次批量 upsert
- 减少 Milvus compaction 压力

### TODO-2：夜间任务防重入 + 失败兜底策略

**背景**：

夜间任务在凌晨 2:00 执行，耗时约 44 秒，期间用户正常查询不做任何限制（凌晨基本无人使用，偶有查询也只是短暂的召回轻微波动，可接受）。需要重点解决的是**任务本身的健壮性**：防止重复执行、失败后数据不一致。

**改造方案**：

| 策略 | 机制 | 说明 |
|------|------|------|
| 任务互斥 | Redis `SETNX brain_pulse:lock`，TTL=300s | 防止 crontab + APScheduler 或多实例同时触发，保证同一时刻只跑一个 |
| 失败重试 | 捕获异常后自动重试 1 次，间隔 30s | 单次网络抖动或 Milvus 短暂不可用时自动恢复 |
| 断点续跑 | 迁移前将 `batch_tasks` 写入 Redis List `brain_pulse:pending_migrations` | 任务中途崩溃后，下次启动先检查是否有未完成的迁移列表，有则续跑而非重算 |
| 回滚保护 | `migrate_batch` 的 delete-flush-insert 两阶段之间记录已删除 chunk_id 列表 | 如果 insert 阶段失败，可从日志/Redis 恢复已删除的 chunk（重新 insert 回原分区） |
| 结果校验 | 迁移完成后对比迁移前后 chunk 总数 | 总数不一致时记录告警日志，标记本次迁移为 `DEGRADED` |
| 锁释放 | `try/finally` + TTL 双保险 | 任务正常结束或异常均释放锁；TTL 兜底防进程崩溃导致死锁 |

**伪代码**：

```python
lock_key = "brain_pulse:lock"
acquired = redis.set(lock_key, "1", nx=True, ex=300)
if not acquired:
    logger.warning("另一个 Brain-Pulse 任务正在执行，跳过本次")
    return

try:
    # 检查是否有上次未完成的迁移
    pending = redis.lrange("brain_pulse:pending_migrations", 0, -1)
    if pending:
        logger.info("发现 %d 条未完成迁移，断点续跑", len(pending))
        collection.migrate_batch(deserialize(pending))
        redis.delete("brain_pulse:pending_migrations")
    else:
        # 正常流程：重算分数 → 决策 → 迁移
        batch_tasks = compute_and_decide(collection, config)
        if batch_tasks:
            redis.rpush("brain_pulse:pending_migrations",
                        *serialize(batch_tasks))
            collection.migrate_batch(batch_tasks)
            redis.delete("brain_pulse:pending_migrations")

    # 迁移后校验
    count_after = len(collection.all_chunks(children_only=True))
    if count_after != expected_count:
        logger.error("迁移后 chunk 总数不一致: expected=%d actual=%d",
                     expected_count, count_after)

except Exception as e:
    logger.error("Brain-Pulse 任务失败: %s，30s 后重试", e)
    time.sleep(30)
    try:
        # 重试一次（续跑未完成的迁移）
        retry_pending(collection)
    except Exception as e2:
        logger.critical("Brain-Pulse 重试仍失败: %s，需人工介入", e2)
        # 触发告警通知（配合 TODO-3）
finally:
    redis.delete(lock_key)
```

**关于在线查询的说明**：

夜间任务期间不做任何查询限制。凌晨 2:00 基本无人使用，即使有偶发查询，影响仅为：某条正在迁移中的 chunk 可能短暂（< 1 秒）查不到，下次查询即恢复。这个代价远小于引入查询降级带来的代码复杂度。

### TODO-3：迁移结果通知与异常告警

**现状**：迁移结果仅写入 `logs/brain_pulse.log`，无主动通知。运维人员需要登录服务器查看日志才能知道昨晚迁移是否正常。

**改造方向**：

| 场景 | 通知方式 | 内容 |
|------|----------|------|
| 正常完成 | 企业微信/钉钉 Webhook | 迁移摘要：promoted=N, demoted=N, 耗时=Ns |
| 执行失败 | 企业微信 + 邮件 | 错误堆栈 + 最后成功的 chunk_id，便于排查 |
| 耗时异常 | 企业微信告警 | 超过阈值（如 120s）时触发，提示可能存在 Milvus 性能问题 |
| 分区异常 | 企业微信告警 | 迁移后 hot 分区占比超过 30% 或 cold 占比超过 60%，提示阈值可能需要调整 |

### TODO-4：阈值自适应调整

**现状**：`promote_threshold=0.60`、`demote_threshold=0.40`、`cold_cutoff=0.15` 均为手动设定的固定值，适用于当前数据规模（~400 子 chunk）。当知识库规模扩大到数万甚至数十万 chunk 时，固定阈值可能不再合理。

**改造方向**：

- 每次夜间任务结束后，记录分区比例到时序数据（如 Redis Sorted Set 或 InfluxDB）
- 当 hot 分区比例连续 7 天持续上升超过 25%，自动微调 `promote_threshold += 0.02`
- 当 cold 分区比例超过 50% 且全局平均分数下降，自动微调 `decay_factor` 增大（衰减更慢）
- 所有自适应调整需有上下界，防止阈值漂移到极端值

### TODO-5：Cold 分区归档与卸载

**现状**：cold 分区始终 load 在内存中（虽然当前 `load` 只加载 hot + warm）。但 cold 分区的数据仍然占用 Milvus 存储空间。

**改造方向**：

| 阶段 | 策略 | 说明 |
|------|------|------|
| 短期 | cold 分区不加载到内存 | 已实现（`load(partition_names=["hot","warm"])`），节省内存 |
| 中期 | cold 数据定期导出到对象存储（S3/MinIO） | 超过 180 天未活跃的 cold chunk 导出为 Parquet，从 Milvus 物理删除 |
| 长期 | 分层存储（Milvus + 对象存储 + 全文检索引擎） | cold 数据退化为纯文本检索（Elasticsearch），向量检索仅保留 hot + warm |

### TODO-6：夜间任务可观测性仪表盘

**现状**：Admin 仪表盘展示的是实时分区数据，缺乏历史趋势。

**改造方向**：

- 每次夜间任务将 `MigrationReport` 写入一张 Milvus 辅助 collection 或 SQLite/PostgreSQL
- Admin 前端增加"迁移历史"Tab，展示：
  - 折线图：每日各分区 chunk 数量变化趋势
  - 柱状图：每日 promote / demote / sink 次数
  - 热力图：chunk 活跃度分布随时间的演变
- 可追溯每一条 chunk 的分区迁移历史（何时从 warm 进入 hot，何时被降级）
