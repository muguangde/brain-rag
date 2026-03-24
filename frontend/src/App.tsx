import { Layout, Menu } from 'antd'
import { Link, Route, Routes } from 'react-router-dom'
import Chat from './pages/Chat'
import Admin from './pages/Admin'

const { Header, Content } = Layout

export default function App() {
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
      </Header>
      <Content style={{ padding: 24 }}>
        <Routes>
          <Route path="/" element={<Chat />} />
          <Route path="/admin" element={<Admin />} />
        </Routes>
      </Content>
    </Layout>
  )
}
