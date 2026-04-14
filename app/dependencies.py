from app.config import get_settings
from app.rag_service import RAGService

_rag_service = None

def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        settings = get_settings()
        _rag_service = RAGService(settings)
    return _rag_service