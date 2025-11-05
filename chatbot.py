"""
LangGraph-based Agentic Chatbot using Gemini with RAG support.
"""
import os
from typing import Annotated, TypedDict, Sequence, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from config import Config
from vector_store import VectorDatabase


class ChatState(TypedDict):
    """State definition for the chat graph."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    context: Optional[str]  # Retrieved context from vector DB


class AgenticChatbot:
    """Agentic chatbot using LangGraph and Gemini with RAG support."""
    
    def __init__(self, use_rag: bool = True):
        """
        Initialize the chatbot with Gemini model and LangGraph.
        
        Args:
            use_rag: Whether to use RAG with vector database (default: True)
        """
        # Validate configuration
        Config.validate()
        
        # Initialize the Gemini model using ChatGoogleGenerativeAI
        # API key is automatically picked up from GOOGLE_API_KEY environment variable
        self.llm = ChatGoogleGenerativeAI(
            model=Config.MODEL_NAME,
            temperature=Config.TEMPERATURE,
            max_tokens=Config.MAX_TOKENS,
        )
        
        # Initialize vector database if RAG is enabled
        self.use_rag = use_rag
        self.vector_db = None
        if use_rag:
            try:
                self.vector_db = VectorDatabase()
                if self.vector_db.is_connected():
                    print("✅ Vector database connected and ready for RAG")
                else:
                    print("⚠️  Vector database not available, RAG disabled")
                    self.use_rag = False
            except Exception as e:
                print(f"⚠️  Could not initialize vector database: {e}")
                print("   Continuing without RAG support")
                self.use_rag = False
        
        # Build the graph
        self.graph = self._build_graph()
        
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        # Create the graph
        workflow = StateGraph(ChatState)
        
        if self.use_rag:
            # Add nodes with RAG
            workflow.add_node("retrieve", self._retrieve_node)
            workflow.add_node("chatbot", self._chatbot_node_with_rag)
            
            # Set entry point and edges
            workflow.set_entry_point("retrieve")
            workflow.add_edge("retrieve", "chatbot")
            workflow.add_edge("chatbot", END)
        else:
            # Simple chatbot without RAG
            workflow.add_node("chatbot", self._chatbot_node)
            workflow.set_entry_point("chatbot")
            workflow.add_edge("chatbot", END)
        
        # Compile the graph
        return workflow.compile()
    
    def _retrieve_node(self, state: ChatState) -> ChatState:
        """
        Retrieve relevant context from vector database.
        
        Args:
            state: Current chat state with messages
            
        Returns:
            Updated state with retrieved context
        """
        # Get the last user message
        messages = state["messages"]
        last_message = messages[-1].content if messages else ""
        
        # Search vector database
        results = self.vector_db.search(last_message, top_k=Config.RETRIEVAL_TOP_K)
        
        # Format context from results
        if results:
            context_parts = []
            for i, result in enumerate(results, 1):
                context_parts.append(f"[Source {i}] {result['text']}")
            context = "\n\n".join(context_parts)
        else:
            context = "No relevant context found."
        
        return {"context": context}
    
    def _chatbot_node(self, state: ChatState) -> ChatState:
        """
        Main chatbot node that processes messages (without RAG).
        
        Args:
            state: Current chat state with messages
            
        Returns:
            Updated state with AI response
        """
        # Get the current messages
        messages = state["messages"]
        
        # Generate response using Gemini
        response = self.llm.invoke(messages)
        
        # Return updated state
        return {"messages": [response]}
    
    def _chatbot_node_with_rag(self, state: ChatState) -> ChatState:
        """
        Chatbot node with RAG - uses retrieved context.
        
        Args:
            state: Current chat state with messages and context
            
        Returns:
            Updated state with AI response
        """
        # Get the current messages and context
        messages = state["messages"]
        context = state.get("context", "")
        
        # Create a new list with context injected before the last user message
        enhanced_messages = list(messages[:-1])  # All messages except the last
        
        # Add context and user message
        if context and context != "No relevant context found.":
            context_message = SystemMessage(
                content=f"Use the following context to help answer the user's question:\n\n{context}\n\nIf the context is relevant, use it in your answer. If not, answer based on your general knowledge."
            )
            enhanced_messages.append(context_message)
        
        enhanced_messages.append(messages[-1])  # Add back the user message
        
        # Generate response using Gemini with context
        response = self.llm.invoke(enhanced_messages)
        
        # Return updated state
        return {"messages": [response]}
    
    def chat(self, user_message: str, history: list = None) -> dict:
        """
        Process a user message and return the chatbot's response.
        
        Args:
            user_message: The user's input message
            history: Optional list of previous messages
            
        Returns:
            Dictionary containing the response and updated history
        """
        # Initialize messages list
        messages = []
        
        # Add system message
        system_message = SystemMessage(
            content="You are a helpful AI assistant. Provide clear, accurate, and helpful responses to user queries."
        )
        messages.append(system_message)
        
        # Add history if provided
        if history:
            messages.extend(history)
        
        # Add current user message
        messages.append(HumanMessage(content=user_message))
        
        # Create initial state
        initial_state = {"messages": messages}
        
        # Run the graph
        result = self.graph.invoke(initial_state)
        
        # Extract the AI response
        ai_response = result["messages"][-1].content
        
        # Build updated history (limit to MAX_HISTORY_LENGTH)
        updated_history = result["messages"][1:]  # Exclude system message from history
        if len(updated_history) > Config.MAX_HISTORY_LENGTH * 2:  # Each turn has 2 messages
            updated_history = updated_history[-(Config.MAX_HISTORY_LENGTH * 2):]
        
        return {
            "response": ai_response,
            "history": updated_history
        }
    
    def stream_chat(self, user_message: str, history: list = None):
        """
        Stream the chatbot's response.
        
        Args:
            user_message: The user's input message
            history: Optional list of previous messages
            
        Yields:
            Chunks of the AI response
        """
        # Initialize messages list
        messages = []
        
        # Add system message
        system_message = SystemMessage(
            content="You are a helpful AI assistant. Provide clear, accurate, and helpful responses to user queries."
        )
        messages.append(system_message)
        
        # Add history if provided
        if history:
            messages.extend(history)
        
        # Add current user message
        messages.append(HumanMessage(content=user_message))
        
        # Stream response from the model
        for chunk in self.llm.stream(messages):
            if hasattr(chunk, 'content'):
                yield chunk.content
    
    def add_knowledge(self, text: str, metadata: Optional[dict] = None) -> str:
        """
        Add knowledge to the vector database.
        
        Args:
            text: The text content to add
            metadata: Optional metadata dictionary
            
        Returns:
            Document ID
        """
        if not self.use_rag or not self.vector_db:
            raise RuntimeError("RAG is not enabled. Initialize chatbot with use_rag=True")
        
        return self.vector_db.add_text(text, metadata)
    
    def add_documents(self, documents: list) -> list:
        """
        Add multiple documents to the vector database.
        
        Args:
            documents: List of dicts with 'text' and optional 'metadata'
            
        Returns:
            List of document IDs
        """
        if not self.use_rag or not self.vector_db:
            raise RuntimeError("RAG is not enabled. Initialize chatbot with use_rag=True")
        
        return self.vector_db.add_documents(documents)
    
    def get_vector_db_info(self) -> dict:
        """Get information about the vector database."""
        if not self.use_rag or not self.vector_db:
            return {"error": "RAG is not enabled"}
        
        return self.vector_db.get_collection_info()


def main():
    """Main function for testing the chatbot."""
    print("Initializing Agentic Chatbot with RAG...")
    chatbot = AgenticChatbot(use_rag=True)
    print("Chatbot initialized successfully!\n")
    
    # Show vector DB info
    if chatbot.use_rag:
        info = chatbot.get_vector_db_info()
        print(f"📊 Vector DB: {info.get('points_count', 0)} documents\n")
    
    # Simple conversation loop
    history = []
    print("Commands:")
    print("  - Type your message to chat")
    print("  - Type 'add: <text>' to add knowledge to vector DB")
    print("  - Type 'info' to see vector DB stats")
    print("  - Type 'quit' or 'exit' to end\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Handle special commands
        if user_input.lower() == 'info':
            if chatbot.use_rag:
                info = chatbot.get_vector_db_info()
                print(f"\n📊 Vector Database Info:")
                for key, value in info.items():
                    print(f"  {key}: {value}")
                print()
            else:
                print("\n⚠️  RAG is not enabled\n")
            continue
        
        if user_input.lower().startswith('add:'):
            if chatbot.use_rag:
                knowledge = user_input[4:].strip()
                if knowledge:
                    doc_id = chatbot.add_knowledge(knowledge)
                    print(f"\n✅ Added to knowledge base (ID: {doc_id})\n")
                else:
                    print("\n⚠️  Please provide text to add\n")
            else:
                print("\n⚠️  RAG is not enabled\n")
            continue
        
        # Get response
        result = chatbot.chat(user_input, history)
        print(f"\nAssistant: {result['response']}\n")
        
        # Update history
        history = result['history']


if __name__ == "__main__":
    main()
