# Agentic Chatbot Backend

A LangGraph-based agentic chatbot powered by Google's Gemini AI with RAG (Retrieval Augmented Generation) support using Qdrant vector database.

## Features

- 🤖 Agentic chatbot using LangGraph
- 🧠 Powered by Google Gemini (gemini-1.5-flash) via `langchain-google-genai`
- �️ **RAG support with Qdrant vector database**
- �💬 Conversation history management
- ⚙️ Configurable via environment variables
- 🔄 Support for both streaming and non-streaming responses
- 📚 Dynamic knowledge base for context-aware responses

## Prerequisites

- Python 3.9 or higher
- Google API Key (for Gemini access)
- Docker and Docker Compose (for Qdrant vector database)

## Setup

1. **Start Qdrant vector database:**
   ```bash
   # From project root
   docker-compose up -d
   ```
   
   This starts Qdrant on `localhost:6333`. See [VECTOR_DB.md](../VECTOR_DB.md) for details.

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` and add your Google API key:
   ```
   GOOGLE_API_KEY=your_actual_api_key_here
   ```

5. **Get a Google API Key:**
   - Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Copy the key to your `.env` file

## Usage

### Run the chatbot in CLI mode:

```bash
python chatbot.py
```

This will start an interactive chat session with RAG support.

**CLI Commands:**
- Type your message to chat
- `add: <text>` - Add knowledge to the vector database
- `info` - View vector database statistics
- `quit` or `exit` - End the conversation

### Use in your own code:

```python
from chatbot import AgenticChatbot

# Initialize the chatbot with RAG
chatbot = AgenticChatbot(use_rag=True)

# Add knowledge to vector database
chatbot.add_knowledge(
    "LangGraph is a framework for building stateful, multi-actor applications with LLMs.",
    metadata={"source": "docs", "topic": "langgraph"}
)

# Chat - automatically uses RAG to retrieve relevant context
result = chatbot.chat("What is LangGraph?")
print(result['response'])

# With conversation history
history = []
result = chatbot.chat("What is Python?", history)
print(result['response'])
history = result['history']

# Continue conversation
result = chatbot.chat("Tell me more about it", history)
print(result['response'])

# Without RAG (optional)
simple_chatbot = AgenticChatbot(use_rag=False)
```

### Working with Vector Database:

```python
from vector_store import VectorDatabase

# Initialize
db = VectorDatabase()

# Add documents
db.add_documents([
    {"text": "Paris is the capital of France.", "metadata": {"category": "geography"}},
    {"text": "Python is a programming language.", "metadata": {"category": "tech"}},
])

# Search
results = db.search("What is the capital of France?", top_k=3)
for result in results:
    print(f"{result['score']:.4f}: {result['text']}")

# Get info
info = db.get_collection_info()
print(f"Total documents: {info['points_count']}")
```

### Streaming responses:

```python
from chatbot import AgenticChatbot

chatbot = AgenticChatbot()

for chunk in chatbot.stream_chat("Tell me a story"):
    print(chunk, end='', flush=True)
```

## Configuration

Edit `.env` to customize the chatbot behavior:

### Core Settings
| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_API_KEY` | Your Google API key | (required) |
| `MODEL_NAME` | Gemini model to use | `gemini-1.5-flash` |
| `TEMPERATURE` | Response randomness (0-1) | `0.7` |
| `MAX_TOKENS` | Maximum response length | `1024` |
| `MAX_HISTORY_LENGTH` | Number of conversation turns to keep | `10` |

### Vector Database Settings
| Variable | Description | Default |
|----------|-------------|---------|
| `QDRANT_HOST` | Qdrant server host | `localhost` |
| `QDRANT_PORT` | Qdrant HTTP port | `6333` |
| `QDRANT_COLLECTION_NAME` | Collection name | `chatbot_knowledge` |
| `EMBEDDING_MODEL` | Embedding model to use | `all-MiniLM-L6-v2` |
| `RETRIEVAL_TOP_K` | Number of documents to retrieve | `5` |
| `SIMILARITY_THRESHOLD` | Minimum similarity score | `0.7` |

See [VECTOR_DB.md](../VECTOR_DB.md) for detailed vector database configuration.

## Project Structure

```
backend/
├── chatbot.py          # Main chatbot implementation with RAG
├── vector_store.py     # Qdrant vector database integration
├── config.py           # Configuration management
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variables template
├── .gitignore         # Git ignore rules
└── README.md          # This file
```

## Architecture

The chatbot uses LangGraph to create a stateful conversation flow with RAG:

### With RAG Enabled (default)
1. **Retrieval Node**: Searches vector database for relevant context
2. **Chatbot Node**: Uses Gemini with retrieved context to generate response
3. **State Management**: Maintains conversation history and context

### Workflow
```
User Input → Retrieve Context from Vector DB → Generate Response with Context → User
```

### Without RAG
Simple linear flow: `User Input → Generate Response → User`

## Next Steps

To extend this chatbot:

- ✅ ~~Add RAG with vector database~~ (Already implemented!)
- Add tools/functions for the agent to use (web search, calculator, etc.)
- Create a FastAPI server for web/API access
- Add more sophisticated agent logic with decision-making nodes
- Implement conversation memory persistence
- Add multi-modal support (images, documents)

## Troubleshooting

**Error: GOOGLE_API_KEY is required**
- Make sure you've created a `.env` file and added your API key

**Import errors**
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Activate your virtual environment

**Rate limiting**
- Google API has rate limits. If you hit them, wait a few moments before retrying

## License

MIT
