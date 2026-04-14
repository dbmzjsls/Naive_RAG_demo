from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
import os
import shutil

from app.config import get_settings, Settings
from app.models import (
    QuestionRequest,
    AnswerResponse,
    DocumentUploadResponse,
    HealthResponse
)
from app.dependencies import get_rag_service
from app.rag_service import RAGService

# 配置项目日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 创建 FastAPI 应用
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("应用启动中...")
    os.makedirs(settings.documents_dir, exist_ok=True)
    os.makedirs(settings.vector_db_dir, exist_ok=True)
    logger.info("✅️ 应用启动完成")

    yield

    logger.info("正在关闭应用...")

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="基于 Langchain 和 FAISS 的文档回答 API"
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/", tags=["root"])
async def root():
    """根路径"""
    return {
        "message": "欢迎使用 RAG 文档问答API",
        "docs":"/docs",
        "health":"/health"
    }

@app.get("/health", tags=["root"])
async def health_check(
        rag_service: RAGService = Depends(get_rag_service)
):
    """健康检查"""
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        vector_db_loaded=rag_service.is_ready()
    )

@app.post("/ask", response_model=AnswerResponse, tags=["Q&A"])
async def ask_question(
        request: QuestionRequest,
        rag_service: RAGService = Depends(get_rag_service)
):
    """
    问答接口

    - **question： 用户问题
    - **top_k: 检索文档数量，默认为3
    """
    try:
        result = await rag_service.ask_question(
            question=request.question,
            top_k=request.top_k
        )
        return AnswerResponse(**result)  # 字典解包成关键字参数并传入
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"问答失败:{e}")
        raise HTTPException(status_code=500, detail="问题回答失败")

@app.post("/upload", response_model=DocumentUploadResponse, tags=["Document"])
async def upload_document(
        file: UploadFile = File(...),
        rag_service: RAGService = Depends(get_rag_service)
):
    """
    上传 PDF文档

    - **file**: PDF文件
    """
    # 验证文件类型
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持 PDF 文件")

    # 保存文件
    file_path = os.path.join(settings.documents_dir, file.filename)
    try:
        with open(file_path, "wb") as buff:
            shutil.copyfileobj(file.file, buff) # 搬运用户上传的文件，并写入硬盘

        # 处理文档
        result = await rag_service.upload_document(file_path)  # 构建RAG索引

        return DocumentUploadResponse(
            filename=file.filename,
            **result
        )

    except Exception as e:
        logger.error(f"上传文档失败：{e}")
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"文档处理失败：{str(e)}")

@app.delete("/documents/{filename}", tags=["Document"])
async def delete_document(filename: str):
    """删除文档（不会从数据库中移除）"""
    file_path = os.path.join(settings.documents_dir, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="文件不存在")

    try:
        os.remove(file_path)
        return {"message":f"文件{filename}已删除"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents", tags=["Document"])
async def list_documents():
    """列出所有已经上传的文档"""
    try:
        files = os.listdir(settings.documents_dir)
        pdf_files = [f for f in files if f.endswith(".pdf")]
        return {
            "count": len(pdf_files),
            "documents": pdf_files
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app",
                host="0.0.0.0",
                port=8000,
                reload=settings.debug
)
