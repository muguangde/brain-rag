import { useState } from 'react'
import { Card, Input, Button, List, Tag, Space, message, Tooltip } from 'antd'
import { SendOutlined, LikeFilled, LikeOutlined, DislikeFilled, DislikeOutlined } from '@ant-design/icons'
import axios from 'axios'

interface Source {
  chunk_id: string
  parent_id?: string
  partition: string
  score: number
  dept_id: string
  vitality_score?: number
  doc_source?: string
  content?: string
  parent_content?: string
}

interface QueryResponse {
  answer: string
  trace_id: string
  sources: Source[]
  confidence: number
}

export default function Chat({ userId = 'default' }: { userId?: string }) {
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [answer, setAnswer] = useState('')
  const [sources, setSources] = useState<Source[]>([])
  const [traceId, setTraceId] = useState('')
  const [confidence, setConfidence] = useState(0)
  const [answerLiked, setAnswerLiked] = useState(false)
  const [answerDisliked, setAnswerDisliked] = useState(false)

  const handleQuery = async () => {
    if (!query.trim()) return
    setLoading(true)
    setAnswer('')
    setSources([])
    setAnswerLiked(false)
    setAnswerDisliked(false)
    try {
      const { data } = await axios.post<QueryResponse>('/api/query', {
        query: query.trim(),
        user_id: userId,
        top_k: 5,
      })
      setAnswer(data.answer)
      setSources(data.sources)
      setTraceId(data.trace_id)
      setConfidence(data.confidence)
    } catch (e: unknown) {
      message.error('查询失败')
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  const handleAnswerFeedback = async (positive: boolean) => {
    if (sources.length === 0) return
    if ((positive && answerLiked) || (!positive && answerDisliked)) return
    try {
      await axios.post('/api/feedback/answer', {
        positive,
        chunks: sources.map((s) => ({
          chunk_id: s.chunk_id,
          parent_id: s.parent_id || '',
          score: s.score,
        })),
      })
      setAnswerLiked(positive)
      setAnswerDisliked(!positive)
      message.success(positive ? '已点赞' : '已点踩')
    } catch {
      message.error('操作失败')
    }
  }

  return (
    <div style={{ maxWidth: 800, margin: '0 auto' }}>
      <Card title="知识问答">
        <Space.Compact style={{ width: '100%', marginBottom: 16 }}>
          <Input
            placeholder="输入问题，如：差旅报销标准是什么"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onPressEnter={handleQuery}
          />
          <Button type="primary" loading={loading} onClick={handleQuery} icon={<SendOutlined />}>
            提问
          </Button>
        </Space.Compact>
        <div style={{ marginBottom: 8, color: '#888', fontSize: 12 }}>试试：</div>
        <Space wrap size="small">
          {[
            '艾科智汇员工手册中关于员工日常礼仪有哪些规定？',
            '信息热力学模块中活力值是如何计算的？',
            'What is the molecular mechanism of H-Ras nanoclustering in lipid bilayers?',
          ].map((q) => (
            <Button
              key={q}
              size="small"
              type="dashed"
              onClick={() => { setQuery(q); }}
            >
              {q}
            </Button>
          ))}
        </Space>

        {answer && (
          <>
            <Card
              size="small"
              title="回答"
              style={{ marginBottom: 16 }}
              extra={
                <Space>
                  <Button
                    type="text"
                    icon={answerLiked ? <LikeFilled /> : <LikeOutlined />}
                    style={{
                      color: answerLiked ? '#faad14' : undefined,
                      transition: 'color 0.2s ease',
                    }}
                    onClick={() => handleAnswerFeedback(true)}
                  />
                  <Button
                    type="text"
                    icon={answerDisliked ? <DislikeFilled /> : <DislikeOutlined />}
                    style={{
                      color: answerDisliked ? '#ff4d4f' : undefined,
                      transition: 'color 0.2s ease',
                    }}
                    onClick={() => handleAnswerFeedback(false)}
                  />
                </Space>
              }
            >
              <pre style={{ whiteSpace: 'pre-wrap', margin: 0 }}>{answer}</pre>
              <div style={{ marginTop: 8 }}>
                <Tag>综合置信度: {(confidence * 100).toFixed(0)}%</Tag>
                {traceId && <Tag>Trace: {traceId}</Tag>}
              </div>
            </Card>

            <Card size="small" title="溯源">
              <List
                size="small"
                dataSource={sources}
                renderItem={(s) => (
                  <List.Item>
                    <List.Item.Meta
                      description={
                        <Space wrap>
                          <Tag color={s.partition === 'hot' ? 'red' : s.partition === 'warm' ? 'orange' : 'blue'}>
                            {s.partition.toUpperCase()}
                          </Tag>
                          {s.content && (
                            <Tooltip
                              title={
                                <div style={{ maxWidth: 500, maxHeight: 300, overflowY: 'auto', whiteSpace: 'pre-wrap', fontSize: 12 }}>
                                  {s.content}
                                </div>
                              }
                              overlayStyle={{ maxWidth: 520 }}
                            >
                              <Tag color="cyan" style={{ cursor: 'pointer' }}>
                                🔍 命中片段
                              </Tag>
                            </Tooltip>
                          )}
                          {s.doc_source && (
                            <Tooltip
                              title={
                                <div style={{ maxWidth: 500, maxHeight: 300, overflowY: 'auto', whiteSpace: 'pre-wrap', fontSize: 12 }}>
                                  {s.parent_content || '无内容'}
                                </div>
                              }
                              overlayStyle={{ maxWidth: 520 }}
                            >
                              <Tag color="geekblue" style={{ cursor: 'pointer' }}>
                                📄 {s.doc_source}
                              </Tag>
                            </Tooltip>
                          )}
                          {s.parent_id && <Tag>ChunkId: {s.chunk_id.slice(0, 8)}...</Tag>}
                          <Tag>置信度: {(s.score * 100).toFixed(0)}%</Tag>
                          <Tag>{s.dept_id}</Tag>
                          {s.vitality_score != null && (
                            <Tag>活力值: {(s.vitality_score * 100).toFixed(0)}%</Tag>
                          )}
                        </Space>
                      }
                    />
                  </List.Item>
                )}
              />
            </Card>
          </>
        )}
      </Card>
    </div>
  )
}
