# Naive RAG Demo

一个基于 LangChain 和 FastAPI 的 RAG（检索增强生成）项目，提供完整的文档问答 API 服务。支持 PDF 文档上传、向量检索和智能问答。

## ✨ 功能特点

- 📄 PDF 文档上传与管理
- 🔍 基于 FAISS 的高效向量检索
- 🤖 集成通义千问大模型（Qwen）
- 🌐 支持多语言嵌入模型
- 💬 RESTful API 智能问答接口
- 🚀 FastAPI 高性能异步服务
- 📊 完整的 API 文档（Swagger UI）

## 🛠️ 技术栈

- **FastAPI**: 现代化 Web 框架
- **LangChain**: RAG 应用框架
- **FAISS**: 向量数据库
- **HuggingFace**: 嵌入模型
- **通义千问**: 大语言模型
- **Pydantic**: 数据验证
- **Uvicorn**: ASGI 服务器

## 📁 项目结构

```
Naive_RAG_demo/
├── app/
│   ├── main.py              # FastAPI 应用入口
│   ├── models.py            # Pydantic 数据模型
│   ├── rag_service.py       # RAG 核心服务
│   ├── config.py            # 配置管理
│   └── dependencies.py      # 依赖注入
├── data/
│   └── documents/           # PDF 文档存储目录
├── vector_db/               # FAISS 向量数据库
├── .env                     # 环境变量配置
├── pyproject.toml           # 项目依赖
├── requirements.txt         # pip 依赖列表
├── README.md                # 项目说明
```

## 🚀 快速开始

### 前置要求

- Python >= 3.10
- UV 包管理器（推荐）或 pip
- 通义千问 API Key

### 安装步骤

#### 方式一：使用 UV（推荐）

```bash
# 克隆项目
git clone <your-repo-url>
cd Naive_RAG_demo

# 安装依赖
uv sync
```

#### 方式二：使用 pip

```bash
# 安装依赖
pip install -r requirements.txt
```

## ⚙️ 配置

创建 `.env` 文件并配置以下环境变量：

```env
# 通义千问 API 配置
DASHSCOPE_API_KEY=your_dashscope_api_key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# HuggingFace Token（可选，用于访问受限模型）
HF_TOKEN=your_huggingface_token

# 应用配置（可选）
DEBUG=false
APP_NAME="RAG Document Q&A API"
APP_VERSION="0.1.0"

# LLM 配置（可选）
LLM_MODEL=qwen-plus
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=2000

# RAG 配置（可选）
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
RETRIEVER_K=3
```

## 🎯 使用方法

### 启动服务

```bash
# 方式一：直接运行
python -m app.main

# 方式二：使用 uvicorn
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 方式三：生产环境
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### 访问 API 文档

启动后访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- 健康检查: http://localhost:8000/health

### API 使用示例

#### 1. 上传文档

```bash
curl -X POST "http://localhost:8000/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_document.pdf"
```

#### 2. 提问

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "RAG 的最新发展有哪些？",
    "top_k": 3
  }'
```

#### 3. 列出文档

```bash
curl -X GET "http://localhost:8000/documents"
```

#### 4. 删除文档

```bash
curl -X DELETE "http://localhost:8000/documents/your_document.pdf"
```

## 🔄 工作流程

```
用户上传 PDF
    ↓
PyPDFLoader 加载文档
    ↓
RecursiveCharacterTextSplitter 切分文本
    ↓
HuggingFace Embeddings 向量化
    ↓
FAISS 构建/更新向量索引
    ↓
保存到本地

用户提问
    ↓
向量化问题
    ↓
FAISS 检索相关文档（Top-K）
    ↓
构建 Prompt（问题 + 上下文）
    ↓
通义千问生成答案
    ↓
返回答案 + 来源文档
```

## 🔧 自定义配置

所有配置都可以通过 `.env` 文件或环境变量修改：

### 嵌入模型选择

```env
# 多语言模型（默认）
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

# 中文优化模型
EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5

# 轻量级模型（更快）
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

### 检索参数调整

```env
RETRIEVER_K=3        # 检索文档数量（1-10）
CHUNK_SIZE=500       # 文本块大小
CHUNK_OVERLAP=50     # 文本块重叠大小
```

### LLM 参数调整

```env
LLM_MODEL=qwen-plus           # 模型选择
LLM_TEMPERATURE=0.7           # 温度（0-1）
LLM_MAX_TOKENS=2000           # 最大输出长度
```

## ⚠️ 注意事项

- 首次运行会下载嵌入模型（约 500MB），需要稳定的网络连接
- 确保有足够的内存处理大型 PDF 文档（建议 4GB+）
- API 密钥请妥善保管，不要提交到版本控制系统
- 生产环境请添加认证和速率限制
- 建议使用 HTTPS 和反向代理（如 Nginx）

## 🧪 测试

```bash
# 安装测试依赖
uv sync --extra dev

# 运行测试
pytest tests/

# 测试覆盖率
pytest --cov=app tests/
```

## 🐳 Docker 部署

```bash
# 构建镜像
docker build -t naive-rag-api .

# 运行容器
docker run -d \
  -p 8000:8000 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/vector_db:/app/vector_db \
  --env-file .env \
  naive-rag-api
```

## 🔍 故障排查

### 问题：向量数据库加载失败
```bash
# 删除旧索引重新构建
rm -rf vector_db/
```

### 问题：内存不足
```env
# 减小参数
CHUNK_SIZE=300
RETRIEVER_K=2
```

### 问题：模型下载失败
```bash
# 设置镜像源
export HF_ENDPOINT=https://hf-mirror.com
```

## 🚀 性能优化

- 使用 `faiss-gpu` 替代 `faiss-cpu`（需要 GPU）
- 启用响应缓存减少重复计算
- 使用更小的嵌入模型提升速度
- 增加 Uvicorn workers 数量处理并发

## 📈 后续计划

- [ ] 添加用户认证和权限管理
- [ ] 支持更多文档格式（Word、TXT、Markdown）
- [ ] 实现对话历史和上下文记忆
- [ ] 添加流式响应（SSE）
- [ ] 集成 LangSmith 监控
- [ ] 添加向量数据库持久化优化
- [ ] 实现多租户支持

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

贡献指南：
1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

MIT License

## 📧 联系方式

如有问题，请通过 GitHub Issues 联系。

---

**⭐ 如果这个项目对你有帮助，请给个 Star！**
