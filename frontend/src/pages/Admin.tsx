import { useState, useEffect } from 'react'
import { Card, Table, Button, Tag, Space, message } from 'antd'
import axios from 'axios'

interface ChunkItem {
  chunk_id: string
  content_preview: string
  visit_count: number
  like_count: number
  vitality_score: number
  partition: string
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
  const [chunks, setChunks] = useState<ChunkItem[]>([])
  const [stats, setStats] = useState<Stats | null>(null)
  const [loading, setLoading] = useState(true)

  const fetchChunks = async () => {
    setLoading(true)
    try {
      const [r1, r2] = await Promise.all([
        axios.get<{ items: ChunkItem[]; total: number }>('/api/admin/chunks'),
        axios.get<Stats>('/api/admin/stats'),
      ])
      setChunks(r1.data.items)
      setStats(r2.data)
    } catch {
      message.error('加载失败')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchChunks()
  }, [])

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
    { title: 'Chunk ID', width: 200,dataIndex: 'chunk_id', key: 'chunk_id', render: (v: string) => v },
    { title: '分区', width: 100,dataIndex: 'partition', key: 'partition', render: (v: string) => <Tag color={v === 'hot' ? 'red' : v === 'warm' ? 'orange' : 'blue'}>{v.toUpperCase()}</Tag> },
    { title: '访问', dataIndex: 'visit_count', key: 'visit_count', width: 70 },
    { title: '点赞', dataIndex: 'like_count', key: 'like_count', width: 70 },
    { title: '活力值', dataIndex: 'vitality_score', key: 'vitality_score', width: 80, render: (v: number) => v.toFixed(4) },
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
      <Card title="分区统计" style={{ marginBottom: 16 }}>
        {stats && (
          <Space>
            <Tag color="red">HOT: {stats.hot}</Tag>
            <Tag color="orange">WARM: {stats.warm}</Tag>
            <Tag color="blue">COLD: {stats.cold}</Tag>
            <Button size="small" onClick={fetchChunks}>
              刷新
            </Button>
          </Space>
        )}
      </Card>

      <Card title="数据资产清单">
        <Table
          columns={columns}
          dataSource={chunks}
          rowKey="chunk_id"
          loading={loading}
          pagination={{ pageSize: 20 }}
          size="small"
        />
      </Card>
    </div>
  )
}
