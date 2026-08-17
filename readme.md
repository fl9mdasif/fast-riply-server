# RAG SaaS Engine — AI Customer Support Solution 🚀

একটি সম্পূর্ণ **Enterprise-grade Retrieval-Augmentation Generation (RAG) SaaS Engine** যা PDF এবং Text ডকুমেন্টস থেকে জ্ঞান আহরণ (extract), Vector Embedding তৈরি, ChromaDB-তে সংরক্ষণ এবং **Google Gemini LLM** ব্যবহার করে সঠিক ও প্রাসঙ্গিক প্রশ্নের উত্তর প্রদান করে।

---

## 📁 Modular Project Structure (Photo Architecture)

```
server-fastapi/
├── README.md                  # Project Documentation
├── requirements.txt           # Python Dependencies
├── .env                       # Environment Variables (GEMINI_API_KEY)
├── .gitignore                 # Git Ignored Files
├── config.yaml                # App, Embedding, Chunking, LLM Configuration
├── main.py                    # FastAPI Application Entry Point
├── src/
│   ├── ingestion/             # PDF & Text Document Loaders (pypdf/txt reader)
│   │   ├── __init__.py
│   │   └── loader.py
│   ├── chunking/              # Paragraph & Sliding-window Text Splitter
│   │   ├── __init__.py
│   │   └── chunker.py
│   ├── embeddings/            # SentenceTransformer Multilingual Embedder
│   │   ├── __init__.py
│   │   └── embedder.py
│   ├── vectordb/              # ChromaDB Persistent Vector Store & Collection Manager
│   │   ├── __init__.py
│   │   └── vector_store.py
│   ├── retrieval/             # Smart Similarity Search & Query Normalization
│   │   ├── __init__.py
│   │   └── retriever.py
│   ├── prompts/               # Customer Support Prompt Templates
│   │   ├── __init__.py
│   │   └── prompt_templates.py
│   ├── llm/                   # Gemini LLM Client & RAG Chain Workflow
│   │   ├── __init__.py
│   │   └── llm_client.py
│   ├── api/                   # FastAPI Endpoints (Upload, Ingest, RAG QA, Search)
│   │   ├── __init__.py
│   │   └── routes.py
│   └── utils/                 # Config loader & Helper Utilities
│       ├── __init__.py
│       └── helpers.py
├── tests/
│   └── test_app.py            # Integration & Component Tests
└── logs/
    └── app.log                # System Logs
```

---

## 🔄 8-Step RAG Pipeline

```
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│ 1. Read File    │ ───►  │ 2. Text Chunks  │ ───►  │ 3. Vector Embed │
│ (PDF/Text)      │       │ (Paragraphs)    │       │ (384-dim)       │
└─────────────────┘       └─────────────────┘       └─────────────────┘
                                                             │
                                                             ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│ 6. Retrieve     │ ◄───  │ 5. Embed Query  │ ◄───  │ 4. ChromaDB     │
│ Top Chunks      │       │ (User Question) │       │ (Persistent)    │
└─────────────────┘       └─────────────────┘       └─────────────────┘
         │
         ▼
┌─────────────────┐       ┌─────────────────┐
│ 7. Prompt       │ ───►  │ 8. Gemini Answer│
│ Context + Q     │       │ + Sources       │
└─────────────────┘       └─────────────────┘
```

1. **Step 1 (Ingestion)**: `.pdf`, `.txt`, `.md` ইত্যাদি ফাইল আপলোড করা হয় এবং Raw Text Extract করা হয়।
2. **Step 2 (Chunking)**: Extract করা টেক্সটকে Paragraphs এবং Overlapping windows-এ ভাগ করা হয়।
3. **Step 3 (Embedding)**: `paraphrase-multilingual-MiniLM-L12-v2` মডেল দিয়ে 384-dimensional Vector তৈরি করা হয়। (বাংলা ও ইংরেজি উভয় ভাষাই সাপোর্ট করে)।
4. **Step 4 (Vector Storage)**: `upsert` মেথড দিয়ে ChromaDB Persistent Storage-এ ডুপ্লিকেট এড়িয়ে ডেটা সেভ করা হয়।
5. **Step 5 (Query Embedding)**: ইউজার প্রশ্ন করলে প্রশ্নের normalized vector তৈরি হয়।
6. **Step 6 (Similarity Search)**: Cosine distance দিয়ে সবচেয়ে কাছাকাছি Chunk-গুলো সংগৃহীত হয়।
7. **Step 7 (Prompt Context)**: রিট্রিভড Context + Question কাস্টমার সাপোর্ট প্রম্পট ফরম্যাটে সাজানো হয়।
8. **Step 8 (LLM Answer Generation)**: Gemini LLM উত্তর তৈরি করে এবং সাথে Source References রিটার্ন করে।

---

## 🛠️ Installation & Setup Guide

### 1. Repository Clone & Setup Environment
```bash
git clone <repo-url>
cd server-fastapi
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Setup `.env`
আপনার প্রজেক্টের রুট ডিরেক্টরিতে একটি `.env` ফাইল তৈরি করুন এবং আপনার **Google Gemini API Key** দিন:
```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```

### 4. Run Application Server
```bash
python main.py
# অথবা uvicorn দিয়ে:
uvicorn main.py:app --reload --port 8000
```
সার্ভার চালু হলে **Swagger UI** দেখুন: `http://localhost:8000/docs`

---

## 🔌 API Endpoints Summary

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/ingest/files/{client_id}` | একক বা একাধিক PDF / Text ফাইল আপলোড ও ChromaDB-তে এম্বেডকরণ |
| `POST` | `/api/ingest/text/{client_id}` | সরাসরি Raw Text ইনজেস্টকরণ |
| `POST` | `/api/rag/{client_id}` | AI Customer Support RAG প্রশ্ন সমাধান endpoint |
| `GET` | `/api/knowledge/{client_id}` | Knowledge base-এ Semantic search |
| `GET` | `/api/knowledge/{client_id}/stats` | Collection স্ট্যাটাস ও ডকুমেন্ট সংখ্যা |
| `DELETE`| `/api/knowledge/{client_id}` | কাস্টমারের সমস্ত জ্ঞানভাণ্ডার রিমুভকরণ |
| `POST` | `/embed` | Text কে 384-dimensional Vector-এ কনভার্টকরণ |

---

## 🧪 Integration Testing

পরীক্ষা চালাতে নিচের কমান্ড দিন:
```bash
python tests/test_app.py
```

---

## ⚙️ Configuration (`config.yaml`)

`config.yaml` ফাইলে মডেল, ডিবি পাথ ও চাঙ্ক সাইজ পরিবর্তন করতে পারবেন:
```yaml
embedding:
  model_name: "paraphrase-multilingual-MiniLM-L12-v2"
  dimension: 384

chunking:
  chunk_size: 500
  chunk_overlap: 50

vectordb:
  path: "./chroma_store"
  distance_metric: "cosine"

retrieval:
  default_threshold: 0.6

llm:
  model: "gemini-2.5-flash"
```
