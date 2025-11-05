"""
Documents router - Handles vector database document management.
"""
from fastapi import APIRouter, HTTPException, UploadFile, File
from typing import List
import io

from models.schemas import (
    DocumentUpload,
    BulkDocumentUpload,
    DocumentUploadResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
    ErrorResponse,
)
from chatbot import AgenticChatbot

router = APIRouter(prefix="/documents", tags=["documents"])

# Global chatbot instance
_chatbot: AgenticChatbot = None


def get_chatbot() -> AgenticChatbot:
    """Get or create chatbot instance."""
    global _chatbot
    if _chatbot is None:
        _chatbot = AgenticChatbot(use_rag=True)
    return _chatbot


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    responses={500: {"model": ErrorResponse}}
)
async def upload_document(document: DocumentUpload):
    """
    Upload a single document to the vector database.
    
    - **text**: The document text content
    - **metadata**: Optional metadata dictionary
    """
    try:
        chatbot = get_chatbot()
        
        if not chatbot.use_rag:
            raise HTTPException(
                status_code=503,
                detail="Vector database not available. Make sure Qdrant is running."
            )
        
        doc_id = chatbot.add_knowledge(document.text, document.metadata)
        
        return DocumentUploadResponse(
            document_ids=[doc_id],
            count=1,
            message="Document uploaded successfully"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading document: {str(e)}")


@router.post(
    "/upload/bulk",
    response_model=DocumentUploadResponse,
    responses={500: {"model": ErrorResponse}}
)
async def upload_documents_bulk(bulk_upload: BulkDocumentUpload):
    """
    Upload multiple documents to the vector database.
    
    - **documents**: List of documents with text and optional metadata
    """
    try:
        chatbot = get_chatbot()
        
        if not chatbot.use_rag:
            raise HTTPException(
                status_code=503,
                detail="Vector database not available. Make sure Qdrant is running."
            )
        
        # Convert to format expected by chatbot
        documents = [
            {"text": doc.text, "metadata": doc.metadata}
            for doc in bulk_upload.documents
        ]
        
        doc_ids = chatbot.add_documents(documents)
        
        return DocumentUploadResponse(
            document_ids=doc_ids,
            count=len(doc_ids),
            message=f"Successfully uploaded {len(doc_ids)} documents"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading documents: {str(e)}")


@router.post(
    "/upload/file",
    response_model=DocumentUploadResponse,
    responses={500: {"model": ErrorResponse}}
)
async def upload_file(
    file: UploadFile = File(...),
    category: str = None
):
    """
    Upload a text file to the vector database.
    
    - **file**: Text file to upload (.txt, .md, etc.)
    - **category**: Optional category for metadata
    """
    try:
        chatbot = get_chatbot()
        
        if not chatbot.use_rag:
            raise HTTPException(
                status_code=503,
                detail="Vector database not available. Make sure Qdrant is running."
            )
        
        # Read file content
        content = await file.read()
        text = content.decode('utf-8')
        
        # Prepare metadata
        metadata = {
            "filename": file.filename,
            "content_type": file.content_type,
        }
        if category:
            metadata["category"] = category
        
        # Upload to vector database
        doc_id = chatbot.add_knowledge(text, metadata)
        
        return DocumentUploadResponse(
            document_ids=[doc_id],
            count=1,
            message=f"File '{file.filename}' uploaded successfully"
        )
    
    except HTTPException:
        raise
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="File must be a valid text file")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading file: {str(e)}")


@router.post(
    "/search",
    response_model=SearchResponse,
    responses={500: {"model": ErrorResponse}}
)
async def search_documents(search: SearchRequest):
    """
    Search for documents in the vector database.
    
    - **query**: Search query text
    - **top_k**: Number of results to return (default: 5)
    - **score_threshold**: Minimum similarity score (default: 0.7)
    """
    try:
        chatbot = get_chatbot()
        
        if not chatbot.use_rag:
            raise HTTPException(
                status_code=503,
                detail="Vector database not available. Make sure Qdrant is running."
            )
        
        results = chatbot.vector_db.search(
            query=search.query,
            top_k=search.top_k,
            score_threshold=search.score_threshold
        )
        
        search_results = [
            SearchResult(
                text=r['text'],
                score=r['score'],
                metadata=r.get('metadata', {})
            )
            for r in results
        ]
        
        return SearchResponse(
            results=search_results,
            count=len(search_results),
            query=search.query
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error searching documents: {str(e)}")


@router.get("/info")
async def get_vector_db_info():
    """Get information about the vector database."""
    try:
        chatbot = get_chatbot()
        
        if not chatbot.use_rag:
            raise HTTPException(
                status_code=503,
                detail="Vector database not available. Make sure Qdrant is running."
            )
        
        info = chatbot.get_vector_db_info()
        
        return {
            "collection_name": info.get('name', 'unknown'),
            "documents_count": info.get('points_count', 0),
            "status": info.get('status', 'unknown')
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting vector DB info: {str(e)}")


@router.delete("/collection")
async def delete_collection():
    """
    Delete the entire vector database collection.
    ⚠️ Warning: This will delete all documents!
    """
    try:
        chatbot = get_chatbot()
        
        if not chatbot.use_rag:
            raise HTTPException(
                status_code=503,
                detail="Vector database not available. Make sure Qdrant is running."
            )
        
        chatbot.vector_db.delete_collection()
        
        return {"message": "Collection deleted successfully. It will be recreated on next upload."}
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting collection: {str(e)}")
