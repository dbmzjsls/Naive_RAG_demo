from pydantic import BaseModel, Field
from typing import List, Optional, Union

class QuestionRequest(BaseModel):
    """问题请求模型"""
    question:str = Field(...,min_length=1, max_length=1000,description="用户问题")
    top_k: Optional[int] = Field(default=3, ge=1, le=10, description="检索文档数量")

    class Config:
        json_schema_extra = {
            "example": {
                "question":"RAG 的最新发展有哪些？",
                "top_k": 3
            }
        }

class SourceDocument(BaseModel):
    """来源文档模型"""
    page:Union[int, str] = Field(...,description="页码")
    content:str = Field(...,description="文档内容片段")

    class Config:
        json_schema_extra = {
            "example": {
                "page": 1,
                "content": "这里是内容..."
            }
        }

class AnswerResponse(BaseModel):
    """回答响应模型"""
    question: str = Field(...,description="用户问题")
    answer: str = Field(...,description="AI回答")
    sources:List[SourceDocument] = Field(default_factory=list,description="来源文档")

    class Config:
        json_schema_extra = {
            "example": {
                "question":"RAG 的最新发展有哪些？",
                "answer": "根据文档，RAG 的最新发展包括...",
                "sources": [
                    {"page": 1, "content": "..."},
                    {"page": 3, "content": "..."}
                ]
            }
        }

class DocumentUploadResponse(BaseModel):
    """文档上传响应"""
    filename: str
    status: str
    message: str
    chunks_count: Optional[int] = None

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    version: str
    vector_db_loaded: bool