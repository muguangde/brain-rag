import { useState } from 'react'
import { Layout, Menu, Select } from 'antd'
import { UserOutlined } from '@ant-design/icons'
import { Link, Route, Routes } from 'react-router-dom'
import Chat from './pages/Chat'
import Admin from './pages/Admin'

const { Header, Content } = Layout

const MOCK_USERS = [
  { user_id: 'default', label: '默认用户（全部权限）' },
  { user_id: 'lihl', label: '技术部 · 李华林' },
  { user_id: 'max', label: '财务部 · 马鑫' },
]

export default function App() {
  const [currentUser, setCurrentUser] = useState('default')

  return (
    <Layout style={{ minHeight: '100vh' }}>
      <Header style={{ display: 'flex', alignItems: 'center' }}>
        <div style={{ color: 'white', marginRight: 24, fontSize: 18 }}>类脑 RAG 知识库</div>
        <Menu theme="dark" mode="horizontal" defaultSelectedKeys={['chat']} style={{ flex: 1 }}>
          <Menu.Item key="chat">
            <Link to="/">知识问答</Link>
          </Menu.Item>
          <Menu.Item key="admin">
            <Link to="/admin">管理仪表盘</Link>
          </Menu.Item>
        </Menu>
        <Select
          value={currentUser}
          onChange={setCurrentUser}
          style={{ width: 200 }}
          suffixIcon={<UserOutlined style={{ color: '#fff' }} />}
          options={MOCK_USERS.map((u) => ({ value: u.user_id, label: u.label }))}
        />
      </Header>
      <Content style={{ padding: 24 }}>
        <Routes>
          <Route path="/" element={<Chat userId={currentUser} />} />
          <Route path="/admin" element={<Admin />} />
        </Routes>
      </Content>
    </Layout>
  )
}
