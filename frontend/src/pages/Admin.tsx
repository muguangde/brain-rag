import { useState, useEffect, useCallback } from 'react'
import { Card, Table, Button, Tag, Space, message } from 'antd'
import axios from 'axios'

const PARTITION_COLORS: Record<string, string> = {
  hot: 'red',
  warm: 'orange',
  cold: 'blue',
}

interface ChunkItem {
  chunk_id: string
  parent_id: string
  content_preview: string
  visit_count: number
  like_count: number
  vitality_score: number
  partition: string
  last_active_ts: number
  dept_id: string
  access_tags: string[]
  doc_source: string
}

interface Stats {
  hot: number
  warm: number
  cold: number
}

export default function Admin() {
  const PAGE_SIZE = 20
  const [chunks, setChunks] = useState<ChunkItem[]>([])
  const [total, setTotal] = useState(0)
  const [stats, setStats] = useState<Stats | null>(null)
  const [loading, setLoading] = useState(true)
  const [activePartition, setActivePartition] = useState<string | null>(null)
  const [currentPage, setCurrentPage] = useState(1)

  const formatDate = (ts: number) => {
    if (!ts) return '-'
    const d = new Date(ts * 1000)
    if (Number.isNaN(d.getTime())) return '-'
    return d.toLocaleDateString('zh-CN')
  }

  const fetchChunks = useCallback(async (partition?: string | null, page?: number) => {
    setLoading(true)
    try {
      const p = page ?? currentPage
      const filter = partition ?? activePartition
      const params: Record<string, string | number> = {
        limit: PAGE_SIZE,
        offset: (p - 1) * PAGE_SIZE,
      }
      if (filter) params.partition = filter
      const [r1, r2] = await Promise.all([
        axios.get<{ items: ChunkItem[]; total: number }>('/api/admin/chunks', { params }),
        axios.get<Stats>('/api/admin/stats'),
      ])
      setChunks(r1.data.items)
      setTotal(r1.data.total)
      setStats(r2.data)
    } catch {
      message.error('加载失败')
    } finally {
      setLoading(false)
    }
  }, [activePartition, currentPage])

  useEffect(() => {
    fetchChunks()
  }, [fetchChunks])

  const onPartitionClick = (p: string) => {
    const next = activePartition === p ? null : p
    setActivePartition(next)
    setCurrentPage(1)
    fetchChunks(next, 1)
  }

  const moveChunk = async (chunkId: string, target: 'hot' | 'warm' | 'cold') => {
    try {
      await axios.post('/api/admin/move', { chunk_id: chunkId, target_partition: target })
      message.success(`已移入 ${target.toUpperCase()}`)
      fetchChunks()
    } catch {
      message.error('操作失败')
    }
  }

  const columns = [
    { title: 'Chunk ID', width: 160, dataIndex: 'chunk_id', key: 'chunk_id', ellipsis: true, render: (v: string) => v.slice(0, 12) + '...' },
    { title: 'Parent ID', width: 130, dataIndex: 'parent_id', key: 'parent_id', ellipsis: true, render: (v: string) => v ? v.slice(0, 10) + '...' : '-' },
    { title: '分区', width: 100, dataIndex: 'partition', key: 'partition', render: (v: string) => <Tag color={PARTITION_COLORS[v] ?? 'default'} style={{ cursor: 'pointer' }} onClick={() => onPartitionClick(v)}>{v.toUpperCase()}</Tag> },
    { title: '访问', dataIndex: 'visit_count', key: 'visit_count', width: 70 },
    { title: '点赞', dataIndex: 'like_count', key: 'like_count', width: 70 },
    { title: '活力值', dataIndex: 'vitality_score', key: 'vitality_score', width: 80, render: (v: number) => v.toFixed(4) },
    { title: '上次使用', dataIndex: 'last_active_ts', key: 'last_active_ts', width: 110, render: (v: number) => formatDate(v) },
    { title: '部门', dataIndex: 'dept_id', key: 'dept_id', width: 90 },
    {
      title: '来源文档',
      dataIndex: 'doc_source',
      key: 'doc_source',
      render: (v: string) => v ? <Tag color="geekblue">{v}</Tag> : '-',
    },
    { title: '内容预览', dataIndex: 'content_preview', key: 'content_preview', ellipsis: true },
    {
      title: '操作',
      key: 'action',
      render: (_: unknown, record: ChunkItem) => (
        <Space size="small">
          {record.partition !== 'hot' && (
            <Button size="small" onClick={() => moveChunk(record.chunk_id, 'hot')}>
              晋升至 Hot
            </Button>
          )}
          {record.partition !== 'warm' && (
            <Button size="small" onClick={() => moveChunk(record.chunk_id, 'warm')}>
              移入 Warm
            </Button>
          )}
          {record.partition !== 'cold' && (
            <Button size="small" onClick={() => moveChunk(record.chunk_id, 'cold')}>
              移入 Cold
            </Button>
          )}
        </Space>
      ),
    },
  ]

  return (
    <div>
      <Card title="分区统计（点击筛选）" style={{ marginBottom: 16 }}>
        {stats && (
          <Space>
            {(['hot', 'warm', 'cold'] as const).map((p) => (
              <Tag
                key={p}
                color={PARTITION_COLORS[p]}
                style={{
                  cursor: 'pointer',
                  border: activePartition === p ? '2px solid #333' : undefined,
                  opacity: activePartition && activePartition !== p ? 0.45 : 1,
                }}
                onClick={() => onPartitionClick(p)}
              >
                {p.toUpperCase()}: {stats[p]}
              </Tag>
            ))}
            {activePartition && (
              <Tag
                closable
                onClose={() => { setActivePartition(null); setCurrentPage(1); fetchChunks(null, 1) }}
              >
                筛选: {activePartition.toUpperCase()}
              </Tag>
            )}
            <Button size="small" onClick={() => { setCurrentPage(1); fetchChunks(null, 1) }}>
              刷新
            </Button>
          </Space>
        )}
      </Card>

      <Card title={`数据资产清单${activePartition ? ` — ${activePartition.toUpperCase()} 分区` : ''} (${total} 条)`}>
        <Table
          columns={columns}
          dataSource={chunks}
          rowKey="chunk_id"
          loading={loading}
          pagination={{
            current: currentPage,
            pageSize: PAGE_SIZE,
            total,
            onChange: (page) => { setCurrentPage(page); fetchChunks(null, page) },
          }}
          size="small"
        />
      </Card>
    </div>
  )
}
