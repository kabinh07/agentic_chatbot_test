"""
Chat router - Handles chat and conversation endpoints.
"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from typing import AsyncIterator
import json

from models.schemas import (
    ChatRequest,
    ChatResponse,
    StreamChatRequest,
    ErrorResponse,
)
from chatbot import AgenticChatbot
from utils.session_manager import session_manager

router = APIRouter(prefix="/chat", tags=["chat"])

# Global chatbot instance
_chatbot: AgenticChatbot = None


def get_chatbot() -> AgenticChatbot:
    """Get or create chatbot instance."""
    global _chatbot
    if _chatbot is None:
        _chatbot = AgenticChatbot(use_rag=True)
    return _chatbot


@router.post(
    "/",
    response_model=ChatResponse,
    responses={500: {"model": ErrorResponse}}
)
async def chat(request: ChatRequest):
    """
    Send a message to the chatbot and get a response.
    
    - **message**: The user's message
    - **session_id**: Optional session ID for conversation history (auto-generated if not provided)
    - **use_rag**: Whether to use RAG for context retrieval (default: True)
    """
    try:
        chatbot = get_chatbot()
        
        # Get or create session
        session_id = request.session_id
        if not session_id:
            session_id = session_manager.create_session()
        elif not session_manager.session_exists(session_id):
            session_manager.create_session()
            # Use the provided session_id
            session_manager._sessions[session_id] = {
                'history': [],
                'created_at': session_manager._sessions[list(session_manager._sessions.keys())[0]]['created_at'],
                'last_accessed': session_manager._sessions[list(session_manager._sessions.keys())[0]]['last_accessed']
            }
        
        # Get conversation history
        history = session_manager.get_history(session_id)
        
        # Get chatbot response
        result = chatbot.chat(request.message, history)
        
        # Update session history
        session_manager.update_history(session_id, result['history'])
        
        # Prepare response with sources if RAG was used
        sources = None
        if request.use_rag and chatbot.use_rag:
            # Get the retrieved documents (for transparency)
            search_results = chatbot.vector_db.search(request.message, top_k=3)
            if search_results:
                sources = [
                    {
                        "text": r['text'][:200] + "..." if len(r['text']) > 200 else r['text'],
                        "score": r['score'],
                        "metadata": r.get('metadata', {})
                    }
                    for r in search_results
                ]
        
        return ChatResponse(
            response=result['response'],
            session_id=session_id,
            sources=sources
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")


@router.post(
    "/stream",
    responses={500: {"model": ErrorResponse}}
)
async def stream_chat(request: StreamChatRequest):
    """
    Stream chat responses in real-time.
    
    - **message**: The user's message
    - **session_id**: Optional session ID for conversation history
    
    Returns a stream of Server-Sent Events (SSE).
    """
    try:
        chatbot = get_chatbot()
        
        # Get or create session
        session_id = request.session_id or session_manager.create_session()
        history = session_manager.get_history(session_id)
        
        async def generate() -> AsyncIterator[str]:
            """Generate streaming response."""
            try:
                full_response = ""
                for chunk in chatbot.stream_chat(request.message, history):
                    full_response += chunk
                    # Send chunk as SSE
                    yield f"data: {json.dumps({'chunk': chunk, 'session_id': session_id})}\n\n"
                
                # Send completion signal
                yield f"data: {json.dumps({'done': True, 'session_id': session_id})}\n\n"
                
                # Update history with complete response
                from langchain_core.messages import HumanMessage, AIMessage
                session_manager.add_to_history(session_id, [
                    HumanMessage(content=request.message),
                    AIMessage(content=full_response)
                ])
                
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error streaming chat: {str(e)}")


@router.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a conversation session.
    
    - **session_id**: The session ID to delete
    """
    if session_manager.delete_session(session_id):
        return {"message": f"Session {session_id} deleted successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/sessions")
async def list_sessions():
    """Get all active sessions."""
    sessions = session_manager.get_all_sessions()
    return {
        "sessions": sessions,
        "total": len(sessions)
    }


@router.post("/sessions/cleanup")
async def cleanup_sessions():
    """Remove expired sessions."""
    session_manager.clear_expired_sessions()
    remaining = len(session_manager.get_all_sessions())
    return {"message": "Expired sessions cleaned up", "remaining_sessions": remaining}
