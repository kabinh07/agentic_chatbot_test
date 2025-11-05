"""
Health and system information router.
"""
from fastapi import APIRouter
from config import Config
from chatbot import AgenticChatbot

router = APIRouter(tags=["health"])

# Global chatbot instance
_chatbot: AgenticChatbot = None


def get_chatbot() -> AgenticChatbot:
    """Get or create chatbot instance."""
    global _chatbot
    if _chatbot is None:
        try:
            _chatbot = AgenticChatbot(use_rag=True)
        except Exception:
            _chatbot = AgenticChatbot(use_rag=False)
    return _chatbot


@router.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Agentic Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@router.get("/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns the API status and Qdrant connection status.
    """
    chatbot = get_chatbot()
    
    qdrant_connected = False
    if chatbot.use_rag and chatbot.vector_db:
        qdrant_connected = chatbot.vector_db.is_connected()
    
    return {
        "status": "healthy",
        "version": "1.0.0",
        "qdrant_connected": qdrant_connected,
        "rag_enabled": chatbot.use_rag
    }


@router.get("/config")
async def get_config():
    """
    Get current configuration (non-sensitive values only).
    """
    return {
        "model_name": Config.MODEL_NAME,
        "embedding_model": Config.EMBEDDING_MODEL,
        "max_history_length": Config.MAX_HISTORY_LENGTH,
        "retrieval_top_k": Config.RETRIEVAL_TOP_K,
        "similarity_threshold": Config.SIMILARITY_THRESHOLD,
        "qdrant_host": Config.QDRANT_HOST,
        "qdrant_port": Config.QDRANT_PORT,
        "qdrant_collection_name": Config.QDRANT_COLLECTION_NAME
    }


@router.get("/stats")
async def get_stats():
    """Get system statistics."""
    chatbot = get_chatbot()
    
    stats = {
        "rag_enabled": chatbot.use_rag,
        "model": Config.MODEL_NAME,
    }
    
    if chatbot.use_rag and chatbot.vector_db:
        try:
            info = chatbot.get_vector_db_info()
            stats["vector_db"] = {
                "connected": True,
                "collection": info.get('name', 'unknown'),
                "documents": info.get('points_count', 0),
                "status": info.get('status', 'unknown')
            }
        except Exception as e:
            stats["vector_db"] = {
                "connected": False,
                "error": str(e)
            }
    else:
        stats["vector_db"] = {
            "connected": False,
            "reason": "RAG not enabled or Qdrant not available"
        }
    
    return stats
