from pymilvus import connections, utility
connections.connect(host='localhost', port=19530, user='root', password='Milvus')
utility.reset_password('root', 'Milvus', 'akzh2026')
print('密码修改成功')
