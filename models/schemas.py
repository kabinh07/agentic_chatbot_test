"""
Pydantic models for API request/response validation.
"""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


# Chat Models
class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    message: str = Field(..., description="User message", min_length=1, max_length=5000)
    session_id: Optional[str] = Field(None, description="Session ID for conversation history")
    use_rag: bool = Field(True, description="Whether to use RAG for this request")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    response: str = Field(..., description="AI assistant response")
    session_id: str = Field(..., description="Session ID for this conversation")
    sources: Optional[List[Dict[str, Any]]] = Field(None, description="Retrieved sources (if RAG used)")


class StreamChatRequest(BaseModel):
    """Request model for streaming chat endpoint."""
    message: str = Field(..., description="User message", min_length=1, max_length=5000)
    session_id: Optional[str] = Field(None, description="Session ID for conversation history")


# Document Models
class DocumentUpload(BaseModel):
    """Request model for uploading a single document."""
    text: str = Field(..., description="Document text content", min_length=1)
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Optional metadata")


class BulkDocumentUpload(BaseModel):
    """Request model for bulk document upload."""
    documents: List[DocumentUpload] = Field(..., description="List of documents to upload", min_items=1)


class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    document_ids: List[str] = Field(..., description="IDs of uploaded documents")
    count: int = Field(..., description="Number of documents uploaded")
    message: str = Field(..., description="Success message")


class SearchRequest(BaseModel):
    """Request model for searching documents."""
    query: str = Field(..., description="Search query", min_length=1, max_length=1000)
    top_k: Optional[int] = Field(5, description="Number of results to return", ge=1, le=20)
    score_threshold: Optional[float] = Field(0.7, description="Minimum similarity score", ge=0.0, le=1.0)


class SearchResult(BaseModel):
    """Model for a single search result."""
    text: str = Field(..., description="Document text")
    score: float = Field(..., description="Similarity score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")


class SearchResponse(BaseModel):
    """Response model for search endpoint."""
    results: List[SearchResult] = Field(..., description="Search results")
    count: int = Field(..., description="Number of results returned")
    query: str = Field(..., description="Original search query")


# Health & Info Models
class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="API status")
    version: str = Field(..., description="API version")
    qdrant_connected: bool = Field(..., description="Qdrant connection status")


class VectorDBInfo(BaseModel):
    """Response model for vector database info."""
    collection_name: str = Field(..., description="Collection name")
    documents_count: int = Field(..., description="Number of documents in collection")
    status: str = Field(..., description="Collection status")


class SessionInfo(BaseModel):
    """Response model for session info."""
    session_id: str = Field(..., description="Session ID")
    message_count: int = Field(..., description="Number of messages in session")


class SessionsResponse(BaseModel):
    """Response model for listing sessions."""
    sessions: List[SessionInfo] = Field(..., description="List of active sessions")
    total: int = Field(..., description="Total number of sessions")


# Error Models
class ErrorResponse(BaseModel):
    """Response model for errors."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")


# Configuration Models
class ConfigResponse(BaseModel):
    """Response model for configuration info."""
    model_name: str = Field(..., description="LLM model name")
    embedding_model: str = Field(..., description="Embedding model name")
    max_history_length: int = Field(..., description="Maximum conversation history length")
    retrieval_top_k: int = Field(..., description="Number of documents retrieved for RAG")
