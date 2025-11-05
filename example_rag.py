"""
Example demonstrating RAG functionality with the agentic chatbot.
"""
from chatbot import AgenticChatbot


def main():
    """Demonstrate RAG with example knowledge base."""
    
    print("=" * 60)
    print("RAG Demonstration - Agentic Chatbot")
    print("=" * 60)
    print()
    
    # Initialize chatbot with RAG
    print("🔧 Initializing chatbot with RAG...")
    chatbot = AgenticChatbot(use_rag=True)
    
    if not chatbot.use_rag:
        print("❌ RAG is not available. Make sure Qdrant is running:")
        print("   docker-compose up -d")
        return
    
    print("✅ Chatbot initialized with RAG support\n")
    
    # Add sample knowledge to the vector database
    print("📚 Adding sample knowledge to vector database...")
    sample_knowledge = [
        {
            "text": "LangGraph is a library for building stateful, multi-actor applications with LLMs. It extends LangChain by providing a way to create cyclical graphs.",
            "metadata": {"source": "documentation", "topic": "langgraph"}
        },
        {
            "text": "Qdrant is a vector similarity search engine. It provides a production-ready service with a convenient API to store, search, and manage points with vectors and additional payloads.",
            "metadata": {"source": "documentation", "topic": "qdrant"}
        },
        {
            "text": "RAG (Retrieval Augmented Generation) is a technique that combines retrieval of relevant documents with text generation. It helps LLMs answer questions more accurately using external knowledge.",
            "metadata": {"source": "documentation", "topic": "rag"}
        },
        {
            "text": "Google Gemini is a family of multimodal large language models developed by Google. It can understand and generate text, code, images, and more.",
            "metadata": {"source": "documentation", "topic": "gemini"}
        },
        {
            "text": "Vector embeddings are numerical representations of text that capture semantic meaning. Similar texts have similar embeddings, enabling semantic search.",
            "metadata": {"source": "documentation", "topic": "embeddings"}
        }
    ]
    
    # Add knowledge to vector database
    doc_ids = chatbot.add_documents(sample_knowledge)
    print(f"✅ Added {len(doc_ids)} documents to knowledge base\n")
    
    # Get vector DB info
    info = chatbot.get_vector_db_info()
    print(f"📊 Vector Database Status:")
    print(f"   Collection: {info.get('name')}")
    print(f"   Documents: {info.get('points_count')}")
    print(f"   Status: {info.get('status')}")
    print()
    
    # Test queries that should use RAG
    print("=" * 60)
    print("Testing RAG with queries")
    print("=" * 60)
    print()
    
    test_queries = [
        "What is LangGraph?",
        "Explain what RAG means",
        "What is Qdrant used for?",
        "Tell me about vector embeddings"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n[Query {i}] {query}")
        print("-" * 60)
        
        result = chatbot.chat(query)
        print(f"💬 Response: {result['response']}")
        print()
    
    print("=" * 60)
    print("Comparison: Same question WITHOUT RAG")
    print("=" * 60)
    print()
    
    # Initialize chatbot without RAG for comparison
    chatbot_no_rag = AgenticChatbot(use_rag=False)
    
    comparison_query = "What is LangGraph?"
    print(f"Query: {comparison_query}\n")
    
    print("WITH RAG:")
    result_rag = chatbot.chat(comparison_query)
    print(f"💬 {result_rag['response']}\n")
    
    print("WITHOUT RAG:")
    result_no_rag = chatbot_no_rag.chat(comparison_query)
    print(f"💬 {result_no_rag['response']}\n")
    
    print("=" * 60)
    print("Notice how the RAG version uses the specific information")
    print("from the knowledge base, while the non-RAG version relies")
    print("only on the LLM's general knowledge.")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure:")
        print("1. Qdrant is running: docker-compose up -d")
        print("2. Dependencies are installed: pip install -r requirements.txt")
        print("3. GOOGLE_API_KEY is set in .env file")
