# Hybrid RAG System with Parent Document Retrieval and Cross-Encoder Reranking

A production-ready Retrieval-Augmented Generation (RAG) system that combines multiple retrieval strategies with advanced reranking to deliver accurate, source-cited answers from large document collections.

## 🌟 Features

- **Hybrid Retrieval**: Combines BM25 (keyword-based) and vector similarity search
- **Parent Document Retrieval**: Maintains context by storing child chunks while retrieving full parent documents
- **Cross-Encoder Reranking**: Uses MS MARCO TinyBERT to rerank results for optimal relevance
- **Multilingual Support**: Handles both English and Turkish queries seamlessly
- **Source Citation**: Automatically cites source documents in responses
- **Persistent Storage**: ChromaDB with Docker for scalable vector storage
- **Efficient Caching**: BM25 retriever caching for faster initialization

## 🏗️ Architecture

```mermaid
graph TB
    A[User Query] --> B[Ensemble Retriever]
    B --> C[BM25 Retriever<br/>Keyword Search]
    B --> D[Parent Document Retriever<br/>Vector Search]
    
    D --> E[ChromaDB<br/>Docker Container]
    D --> F[Local File Store<br/>Parent Documents]
    
    C --> G[First Pass Results<br/>TOP_K=20]
    D --> G
    
    G --> H[Cross-Encoder Reranker<br/>MS MARCO TinyBERT]
    H --> I[Reranked Results<br/>TOP_K=5]
    
    I --> J[Context Assembly<br/>with Source Tags]
    J --> K[LLM Prompt<br/>Gemma 27B]
    K --> L[Generated Answer<br/>with Citations]
    
    M[Document Loader] --> N[Recursive Splitter<br/>Parent: 2000 chars]
    N --> O[Child Splitter<br/>400 chars]
    O --> E
    N --> F
    
    style E fill:#326CE5,stroke:#fff,stroke-width:2px,color:#fff
    style H fill:#FF6B6B,stroke:#fff,stroke-width:2px,color:#fff
    style K fill:#4ECDC4,stroke:#fff,stroke-width:2px,color:#fff
```

## 📋 System Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Vector Database** | ChromaDB (Docker) | Stores document embeddings for semantic search |
| **Embeddings** | HuggingFace `paraphrase-multilingual-mpnet-base-v2` | Converts text to vector representations |
| **BM25 Retriever** | Langchain BM25 | Keyword-based lexical search |
| **Parent Document Store** | Local File Store (Pickle) | Maintains full document context |
| **Reranker** | Cross-Encoder `ms-marco-TinyBERT-L-2` | Reranks results by relevance |
| **LLM** | Gemma 27B (via Ollama) | Generates final answers |
| **Orchestration** | Langchain | Chains components together |

## 🚀 Installation

### Prerequisites

- Python 3.11+
- Docker and Docker Compose
- CUDA-capable GPU (recommended for LLM)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/hybrid-rag-system.git
cd hybrid-rag-system
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Start ChromaDB Docker container**
```bash
docker run -d -p 8000:8000 chromadb/chroma
```

4. **Configure Ollama**
```bash
# Install Ollama from https://ollama.ai
ollama pull gemma:27b
```

5. **Prepare your data**
Place your JSON files in the `./database/` directory. Expected format:
```json
{
  "data": [
    {
      "title": "Document Title",
      "paragraphs": [
        {
          "context": "Your text content here..."
        }
      ]
    }
  ]
}
```

## 📊 Configuration

Edit the constants in `parent_doc_rag.py`:

```python
OLLAMA_MODEL_ID = "gemma3:27b"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-TinyBERT-L-2"
CHROMA_HOST = "localhost"
CHROMA_PORT = 8000
TOP_K_RETRIEVAL = 20  # Initial retrieval pool
TOP_K_RERANK = 5      # Final documents sent to LLM
```

## 🎯 Usage

### Initial Database Setup
```bash
python croma_db_update.py
```

### Run Queries
```bash
python parent_doc_rag.py
```

### Programmatic Usage
```python
from parent_doc_rag import create_reranked_rag_chain, test_reranked_rag_query
from croma_db_update import get_retrievers
import chromadb

# Initialize
client = chromadb.HttpClient(host="localhost", port=8000)
parent_ret, bm25_ret = get_retrievers("./database/", client, "rag_test_data", bm_ret=True)
llm, prompt = create_reranked_rag_chain()

# Query
test_reranked_rag_query(llm, prompt, ensemble_retriever, "Your question here")
```

## 📈 Performance Results

### Evaluation Metrics

| Query Type | Response Time | Accuracy | Source Citation |
|------------|--------------|----------|-----------------|
| **Factual (Turkish)** | 7.95s | ✅ Correct | ✅ Full citation |
| **Multi-hop (English)** | 5.66s | ✅ Correct | ✅ Full citation |
| **Location-based** | 6.92s | ✅ Correct | ✅ Full citation |
| **Complex Physics** | 6.57s | ✅ Correct | ✅ Full citation |
| **Geographic Reasoning** | 7.06s | ⚠️ Partially correct | ✅ Full citation |
| **Multi-reason Analysis** | 11.63s | ✅ Correct | ✅ Full citation |

### Sample Outputs

#### Query 1: Historical Fact (Turkish)
**Q:** "Rollo'nun Vikinglerinin torunları hangi dili ve dini benimsedi?"

**A:** Rollo'nun Vikinglerinin torunları Katolikliği (Hıristiyanlığı) benimsedi ve Eski İskandinav dilinin yerini yerel halkın Gallo-Romance dili aldı ([KAYNAK: squad-tr-dev-v1.0.0-excluded.json | Normanlar]).

**Time:** 7.95s

---

#### Query 2: Technical Definition
**Q:** "What is the metric term less used than the Newton, and what is it sometimes referred to?"

**A:** The kilogram-force (kgf) is a metric counterpart to the pound-force, and is sometimes referred to as kilopond (Source: dev-v1.1.json).

**Time:** 5.66s

---

#### Query 3: Location Reference
**Q:** "What is the location of the grotto that the University of Notre Dame's grotto is a replica of, where the Virgin Mary allegedly appeared in 1858?"

**A:** The University of Notre Dame's grotto is a replica of the grotto at Lourdes, France, where the Virgin Mary reputedly appeared to Saint Bernadette Soubirous in 1858 (Source: train-v1.1.json | University_of_Notre_Dame).

**Time:** 6.92s

---

#### Query 4: Complex Multi-hop
**Q:** "Is the reason for omitting the Roman numeral 'L' from the Super Bowl 50 logo due to its aesthetic incompatibility with Arabic numerals, or is it related to the league's emphasis on the 'golden anniversary'?"

**A:** According to [KAYNAK: dev-v1.1.json | Super_Bowl_50], a primary reason for the change was the difficulty of designing an aesthetically pleasing logo with the letter "L" using the standardized logo template introduced at Super Bowl XLV. Additionally, the league emphasized the "golden anniversary" with various gold-themed initiatives, and temporarily suspended the tradition of naming each Super Bowl game with Roman numerals so that the logo could prominently feature the Arabic numerals 50.

**Time:** 11.63s

## 🔧 How It Works

### 1. Document Ingestion
- Documents are split into parent chunks (2000 chars) and child chunks (400 chars)
- Child chunks are embedded and stored in ChromaDB
- Parent documents are stored in local file store
- Deduplication using MD5 hashing prevents redundant storage

### 2. Retrieval Process
- **BM25 Retriever**: Performs keyword matching (weight: 0.5)
- **Vector Retriever**: Performs semantic similarity search (weight: 0.5)
- Both retrievers fetch TOP_K=20 documents

### 3. Reranking
- Cross-encoder scores each (query, document) pair
- Documents are sorted by relevance score
- Top 5 documents are selected for LLM context

### 4. Answer Generation
- Context is assembled with source metadata
- LLM generates answer in the query's language
- Response includes inline citations

## 🎓 Key Design Decisions

### Why Parent Document Retrieval?
Small chunks improve retrieval precision but lack context. This approach:
- Retrieves based on focused child chunks (400 chars)
- Returns full parent documents (2000 chars) to LLM
- Maintains semantic coherence while enabling precise matching

### Why Hybrid Search?
- **BM25** excels at exact keyword matches and rare terms
- **Vector Search** captures semantic meaning and paraphrases
- **Ensemble** combines strengths of both approaches

### Why Cross-Encoder Reranking?
- Initial retrieval casts a wide net (20 documents)
- Cross-encoder deeply analyzes query-document relevance
- Reduces LLM context to only the most relevant 5 documents
- Significantly improves answer accuracy

## 📦 Project Structure

```
.
├── parent_doc_rag.py           # Main RAG query interface
├── croma_db_update.py          # Database initialization & updates
├── database/                   # JSON document storage
├── parent_docs_store/          # Local parent document cache
├── bm25_retriever.pkl         # BM25 index cache
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```


## 🙏 Acknowledgments

- [Langchain](https://langchain.com/) for RAG orchestration
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [Sentence Transformers](https://www.sbert.net/) for embeddings and reranking
- [Ollama](https://ollama.ai/) for local LLM inference


**⭐ If you find this project useful, please give it a star!**
