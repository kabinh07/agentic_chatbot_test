"""
Session manager for handling conversation histories.
"""
from typing import Dict, List, Optional
from langchain_core.messages import BaseMessage
import uuid
from datetime import datetime, timedelta


class SessionManager:
    """Manages conversation sessions and history."""
    
    def __init__(self, session_timeout_minutes: int = 60):
        """
        Initialize session manager.
        
        Args:
            session_timeout_minutes: Minutes before a session expires
        """
        self._sessions: Dict[str, Dict] = {}
        self._timeout = timedelta(minutes=session_timeout_minutes)
    
    def create_session(self) -> str:
        """
        Create a new session.
        
        Returns:
            Session ID
        """
        session_id = str(uuid.uuid4())
        self._sessions[session_id] = {
            'history': [],
            'created_at': datetime.now(),
            'last_accessed': datetime.now()
        }
        return session_id
    
    def get_history(self, session_id: str) -> List[BaseMessage]:
        """
        Get conversation history for a session.
        
        Args:
            session_id: Session ID
            
        Returns:
            List of messages
        """
        if session_id not in self._sessions:
            return []
        
        # Update last accessed time
        self._sessions[session_id]['last_accessed'] = datetime.now()
        return self._sessions[session_id]['history']
    
    def add_to_history(self, session_id: str, messages: List[BaseMessage]):
        """
        Add messages to session history.
        
        Args:
            session_id: Session ID
            messages: Messages to add
        """
        if session_id not in self._sessions:
            self.create_session()
            self._sessions[session_id] = {
                'history': [],
                'created_at': datetime.now(),
                'last_accessed': datetime.now()
            }
        
        self._sessions[session_id]['history'].extend(messages)
        self._sessions[session_id]['last_accessed'] = datetime.now()
    
    def update_history(self, session_id: str, history: List[BaseMessage]):
        """
        Update entire history for a session.
        
        Args:
            session_id: Session ID
            history: New history
        """
        if session_id not in self._sessions:
            self._sessions[session_id] = {
                'history': [],
                'created_at': datetime.now(),
                'last_accessed': datetime.now()
            }
        
        self._sessions[session_id]['history'] = history
        self._sessions[session_id]['last_accessed'] = datetime.now()
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session.
        
        Args:
            session_id: Session ID
            
        Returns:
            True if deleted, False if not found
        """
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False
    
    def clear_expired_sessions(self):
        """Remove expired sessions."""
        now = datetime.now()
        expired = [
            sid for sid, data in self._sessions.items()
            if now - data['last_accessed'] > self._timeout
        ]
        for sid in expired:
            del self._sessions[sid]
    
    def get_all_sessions(self) -> List[Dict]:
        """
        Get info about all active sessions.
        
        Returns:
            List of session info dictionaries
        """
        sessions = []
        for sid, data in self._sessions.items():
            sessions.append({
                'session_id': sid,
                'message_count': len(data['history']),
                'created_at': data['created_at'].isoformat(),
                'last_accessed': data['last_accessed'].isoformat()
            })
        return sessions
    
    def session_exists(self, session_id: str) -> bool:
        """
        Check if session exists.
        
        Args:
            session_id: Session ID
            
        Returns:
            True if exists
        """
        return session_id in self._sessions


# Global session manager instance
session_manager = SessionManager()
