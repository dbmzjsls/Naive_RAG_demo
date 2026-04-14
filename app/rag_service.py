import os
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from pydantic import SecretStr
from huggingface_hub import login
import logging

from app.config import Settings

# 日志
logger = logging.getLogger(__name__)

class RAGService:
    """RAG服务类"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embeddings = None
        self.vector_db = None
        self.llm = None
        self.rag_chain = None

        self._initialize()

    def _initialize(self):
        """初始化服务"""
        # 登录 HuggingFace
        if self.settings.hf_token:
            login(self.settings.hf_token)
            logger.info("✅️ HuggingFace 登录成功")

        # 初始化 LLM
        self.llm = ChatOpenAI(
            api_key=SecretStr(self.settings.dashscope_api_key),
            base_url=self.settings.dashscope_base_url,
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        logger.info("✅️ LLM 初始化成功")

        # 初始化嵌入模型
        self.embeddings = HuggingFaceEmbeddings(
            model_name = self.settings.embedding_model
        )
        logger.info("✅️ 嵌入模型加载成功")

        # 创建向量数据库，若有则直接加载
        self._load_or_create_vector_db()

    def _load_or_create_vector_db(self):
        """加载或创建向量数据库"""
        if os.path.exists(self.settings.vector_db_path):
            try:
                self.vector_db = FAISS.load_local(
                    self.settings.vector_db_dir,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                logger.info("✅️ 向量数据库加载成功")
                self._build_rag_chain()
            except Exception as e:
                logger.warning(f"⚠️ 加载向量数据库失败：{e}")
                self.vector_db = None
        else:
            logger.info("正在建立向量数据库...")

    def _build_rag_chain(self):
        """构建RAG链"""
        if not self.vector_db:
            return

        retriever = self.vector_db.as_retriever(
            search_kwargs={"k": self.settings.retriever_k}
        )

        template = """你是一个专业的AI助手。请根据提供的上下文回答问题，如果上下文没有提到，请你说不知道
        上下文：
        {context}
        问题：
        {question}
        回答："""
        prompt = ChatPromptTemplate.from_template(template)

        def format_docs(docs: List[Document]) -> str:
            return "\n\n".join(doc.page_content for doc in docs)

        self.rag_chain = (
            {"context":retriever | format_docs,"question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        logger.info("✅️ RAG 链构建成功")

    async def ask_question(self, question: str, top_k: int = 3) -> Dict:
        """问答接口"""
        if not self.rag_chain:
            raise ValueError("向量数据库未初始化，请先上传文档")

        # 检索相关文档
        retriever = self.vector_db.as_retriever(search_kwargs={"k": top_k})
        docs = retriever.invoke(question)

        # 生成答案
        answer = self.rag_chain.invoke(question)

        # 构建来源信息
        sources = [
            {
                "page": doc.metadata.get("page","unknown"),
                "content": doc.page_content[:200] + "..."
            }
            for doc in docs
        ]

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    async def upload_document(self, file_path: str) -> Dict:
        """上传并处理文档"""
        try:
            # 加载PDF
            loader = PyPDFLoader(file_path)
            documents = loader.load()

            # 切分文档
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap
            )
            chunks = text_splitter.split_documents(documents)

            # 更新向量数据库
            if self.vector_db is None:
                self.vector_db = FAISS.from_documents(
                    chunks, self.embeddings
                )
            else:
                self.vector_db.add_documents(chunks)

            # 保存向量数据库
            os.makedirs(self.settings.vector_db_dir, exist_ok=True)
            self.vector_db.save_local(self.settings.vector_db_dir)

            # 重建 RAG 链
            self._build_rag_chain()

            logger.info(f"✅️ 已成功处理文档：{file_path}")
            return {
                "status": "success",
                "message":"文档上传并索引成功",
                "chunks_count": len(chunks)
            }

        except Exception as e:
            logger.error(e)
            raise

    def is_ready(self) -> bool:
        """检查服务是否就绪"""
        return self.vector_db is not None and self.rag_chain is not None
