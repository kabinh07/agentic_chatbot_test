"""
Vector database integration using Qdrant.
"""
from typing import List, Dict, Optional, Any
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from config import Config
import uuid


class VectorDatabase:
    """Manages Qdrant vector database operations."""
    
    def __init__(self):
        """Initialize Qdrant client and embeddings."""
        # Initialize embeddings model
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize Qdrant client (HTTP only, no gRPC)
        if Config.QDRANT_API_KEY:
            # For Qdrant Cloud
            self.client = QdrantClient(
                url=f"https://{Config.QDRANT_HOST}",
                api_key=Config.QDRANT_API_KEY,
                prefer_grpc=False,
            )
        else:
            # For local Qdrant instance (HTTP only)
            self.client = QdrantClient(
                host=Config.QDRANT_HOST,
                port=Config.QDRANT_PORT,
                prefer_grpc=False,
            )
        
        # Initialize collection
        self._init_collection()
        
        # Initialize LangChain vector store
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=Config.QDRANT_COLLECTION_NAME,
            embedding=self.embeddings,
        )
    
    def _init_collection(self):
        """Initialize or verify Qdrant collection exists."""
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_exists = any(
                col.name == Config.QDRANT_COLLECTION_NAME 
                for col in collections
            )
            
            if not collection_exists:
                # Create collection with vector configuration
                self.client.create_collection(
                    collection_name=Config.QDRANT_COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=Config.EMBEDDING_DIMENSION,
                        distance=Distance.COSINE,
                    ),
                )
                print(f"✅ Created Qdrant collection: {Config.QDRANT_COLLECTION_NAME}")
            else:
                print(f"✅ Connected to existing Qdrant collection: {Config.QDRANT_COLLECTION_NAME}")
                
        except Exception as e:
            print(f"⚠️  Warning: Could not initialize Qdrant collection: {e}")
            print("Make sure Qdrant is running (e.g., via Docker)")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """
        Add documents to the vector database.
        
        Args:
            documents: List of dictionaries with 'text' and optional 'metadata'
            
        Returns:
            List of document IDs
        """
        # Convert to LangChain Document format
        docs = [
            Document(
                page_content=doc.get('text', ''),
                metadata=doc.get('metadata', {})
            )
            for doc in documents
        ]
        
        # Add to vector store
        ids = self.vector_store.add_documents(docs)
        print(f"✅ Added {len(ids)} documents to vector database")
        return ids
    
    def add_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Add a single text document to the vector database.
        
        Args:
            text: The text content to add
            metadata: Optional metadata dictionary
            
        Returns:
            Document ID
        """
        return self.add_documents([{
            'text': text,
            'metadata': metadata or {}
        }])[0]
    
    def search(
        self, 
        query: str, 
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents in the vector database.
        
        Args:
            query: Search query text
            top_k: Number of results to return (default: from Config)
            score_threshold: Minimum similarity score (default: from Config)
            filter_metadata: Optional metadata filters
            
        Returns:
            List of dictionaries with 'text', 'metadata', and 'score'
        """
        top_k = top_k or Config.RETRIEVAL_TOP_K
        score_threshold = score_threshold or Config.SIMILARITY_THRESHOLD
        
        # Perform similarity search
        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=top_k,
            score_threshold=score_threshold,
        )
        
        # Format results
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                'text': doc.page_content,
                'metadata': doc.metadata,
                'score': float(score)
            })
        
        return formatted_results
    
    def delete_collection(self):
        """Delete the entire collection."""
        try:
            self.client.delete_collection(Config.QDRANT_COLLECTION_NAME)
            print(f"✅ Deleted collection: {Config.QDRANT_COLLECTION_NAME}")
        except Exception as e:
            print(f"⚠️  Error deleting collection: {e}")
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        try:
            info = self.client.get_collection(Config.QDRANT_COLLECTION_NAME)
            return {
                'name': Config.QDRANT_COLLECTION_NAME,
                'vectors_count': info.vectors_count,
                'points_count': info.points_count,
                'status': info.status,
            }
        except Exception as e:
            return {'error': str(e)}
    
    def is_connected(self) -> bool:
        """Check if connected to Qdrant."""
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False


# Utility function for easy access
def get_vector_db() -> VectorDatabase:
    """Get or create vector database instance."""
    return VectorDatabase()


if __name__ == "__main__":
    """Test the vector database connection."""
    print("Testing Qdrant Vector Database Connection...")
    
    try:
        db = VectorDatabase()
        
        if db.is_connected():
            print("\n✅ Successfully connected to Qdrant!")
            
            # Get collection info
            info = db.get_collection_info()
            print(f"\n📊 Collection Info:")
            for key, value in info.items():
                print(f"  {key}: {value}")
            
            # Test adding a document
            print("\n📝 Testing document addition...")
            doc_id = db.add_text(
                "Md Kabin Hasan is a software engineer specializing in AI and ML.",
                metadata={"source": "test", "category": "documentation"}
            )
            print(f"  Added document with ID: {doc_id}")
            
            # Test searching
            print("\n🔍 Testing search...")
            results = db.search("What is LangGraph?", top_k=1)
            if results:
                print(f"  Found {len(results)} result(s)")
                print(f"  Top result: {results[0]['text'][:100]}...")
                print(f"  Score: {results[0]['score']:.4f}")
            else:
                print("  No results found")
                
        else:
            print("\n❌ Could not connect to Qdrant")
            print("Make sure Qdrant is running. You can start it with:")
            print("  docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant")
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure Qdrant is running. You can start it with:")
        print("  docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant")
