# RAG SaaS API Guide & Reference 📖

This guide provides complete documentation for integrating and using the **RAG SaaS Engine** REST APIs for AI Customer Support.

Base URL: `http://localhost:8000`  
Swagger Interactive UI: `http://localhost:8000/docs`

---

## Table of Contents
1. [Overview](#overview)
2. [Client Isolation Architecture](#client-isolation-architecture)
3. [Endpoints Reference](#endpoints-reference)
   - [1. Upload & Ingest Files](#1-upload--ingest-files)
   - [2. Ingest Raw Text](#2-ingest-raw-text)
   - [3. RAG AI Question & Answering](#3-rag-ai-question--answering)
   - [4. Semantic Search Knowledge Base](#4-semantic-search-knowledge-base)
   - [5. Get Knowledge Base Stats](#5-get-knowledge-base-stats)
   - [6. Delete Knowledge Base](#6-delete-knowledge-base)
   - [7. Generate Text Embedding](#7-generate-text-embedding)
4. [Integration Code Examples (cURL, JavaScript, Python)](#integration-code-examples)

---

## Overview

The RAG SaaS API enables multi-tenant SaaS applications to build AI Customer Support bots. Each tenant/client is identified by a unique `client_id` (e.g., `acme_corp`, `client_101`, `test_client`).

---

## Client Isolation Architecture

All document vectors, chunks, and metadata are isolated into dedicated ChromaDB collections named `{client_id}_knowledge`.
- `client_id` parameter in URL automatically routes queries to that client's isolated vector database.

---

## Endpoints Reference

### 1. Upload & Ingest Files
**`POST /api/ingest/files/{client_id}`**

Uploads one or multiple `.pdf`, `.txt`, or `.md` files. The API extracts text, chunks it into overlapping sections, generates 384-dimensional multilingual embeddings, and stores them in ChromaDB.

* **Headers**: `Content-Type: multipart/form-data`
* **Path Parameters**:
  - `client_id` (string, required): Unique identifier for the client/tenant.
* **Request Body**:
  - `files` (file binary, required): One or multiple files.

#### Sample Response:
```json
{
  "message": "Successfully processed 1 file(s).",
  "client_id": "test_client",
  "total_chunks_indexed": 8,
  "file_details": [
    {
      "filename": "customer_faq.pdf",
      "status": "success",
      "extracted_pages": 3,
      "chunks_created": 8
    }
  ]
}
```

---

### 2. Ingest Raw Text
**`POST /api/ingest/text/{client_id}`**

Directly ingests a raw string of text into a client's knowledge base.

* **Headers**: `Content-Type: application/json`
* **Request Body**:
```json
{
  "text": "আমাদের শোরুমের সময়সূচী: প্রতিদিন সকাল ১০টা থেকে রাত ৯টা পর্যন্ত খোলা থাকে।",
  "source_name": "manual_policy",
  "metadata": {
    "category": "store_info"
  }
}
```

#### Sample Response:
```json
{
  "message": "Text successfully indexed.",
  "client_id": "test_client",
  "chunks_indexed": 1
}
```

---

### 3. RAG AI Question & Answering
**`POST /api/rag/{client_id}`**

The core AI Customer Support endpoint. Takes a user question, performs semantic search against the client's ChromaDB collection, formats relevant chunks into context, and generates an answer using Google Gemini LLM.

* **Headers**: `Content-Type: application/json`
* **Request Body**:
```json
{
  "question": "শোরুম কখন খোলা থাকে?",
  "threshold": 0.6
}
```

#### Sample Response:
```json
{
  "client_id": "test_client",
  "question": "শোরুম কখন খোলা থাকে?",
  "answer": "আমাদের শোরুম প্রতিদিন সকাল ১০টা থেকে রাত ৯টা পর্যন্ত খোলা থাকে।",
  "sources": [
    {
      "text_snippet": "আমাদের শোরুমের সময়সূচী: প্রতিদিন সকাল ১০টা থেকে রাত ৯টা পর্যন্ত খোলা থাকে।...",
      "similarity": 0.8921,
      "source": "manual_policy",
      "page": 1
    }
  ],
  "retrieved_count": 1
}
```

---

### 4. Semantic Search Knowledge Base
**`GET /api/knowledge/{client_id}?q={search_query}&threshold=0.6`**

Performs raw similarity search in the vector database without sending the context to LLM. Useful for internal search or debugging matches.

* **Query Parameters**:
  - `q` (string, required): Search query text.
  - `threshold` (float, optional, default: `0.6`): Minimum similarity score threshold (0.0 to 1.0).

#### Sample Response:
```json
{
  "client_id": "test_client",
  "query": "শোরুম সময়সূচী",
  "threshold": 0.6,
  "results_count": 1,
  "results": [
    {
      "text": "আমাদের শোরুমের সময়সূচী: প্রতিদিন সকাল ১০টা থেকে রাত ৯টা পর্যন্ত...",
      "similarity": 0.8654,
      "metadata": {
        "source": "manual_policy",
        "char_count": 78
      }
    }
  ]
}
```

---

### 5. Get Knowledge Base Stats
**`GET /api/knowledge/{client_id}/stats`**

Checks if a client's knowledge collection exists and returns total indexed vector chunks count.

#### Sample Response:
```json
{
  "client_id": "test_client",
  "collection_name": "test_client_knowledge",
  "document_count": 9,
  "exists": true
}
```

---

### 6. Delete Knowledge Base
**`DELETE /api/knowledge/{client_id}`**

Deletes a client's entire vector store collection from ChromaDB.

#### Sample Response:
```json
{
  "message": "Knowledge base for client 'test_client' deleted successfully."
}
```

---

### 7. Generate Text Embedding
**`POST /embed`**

Utility endpoint to convert any string of text into a 384-dimensional vector embedding.

* **Request Body**:
```json
{
  "text": "RAG System Test"
}
```

#### Sample Response:
```json
{
  "model": "paraphrase-multilingual-MiniLM-L12-v2",
  "dimension": 384,
  "vector_sample": [-0.0241, 0.0812, 0.0153, -0.0931, 0.0412],
  "full_vector": [...]
}
```

---

## Integration Code Examples

### 1. JavaScript / Next.js (Ask Question)
```javascript
async function askAI(clientId, question) {
  const response = await fetch(`http://localhost:8000/api/rag/${clientId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });

  const data = await response.json();
  console.log("AI Answer:", data.answer);
  console.log("Sources Used:", data.sources);
  return data;
}

// Example invocation
askAI("acme_corp", "What is your refund policy?");
```

### 2. Python (Upload PDF Files)
```python
import requests

url = "http://localhost:8000/api/ingest/files/acme_corp"
files = [
    ("files", ("faq.pdf", open("faq.pdf", "rb"), "application/pdf")),
    ("files", ("terms.txt", open("terms.txt", "rb"), "text/plain"))
]

response = requests.post(url, files=files)
print(response.json())
```

### 3. cURL (Ask Question)
```bash
curl -X 'POST' \
  'http://localhost:8000/api/rag/test_client' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "question": "What are your support hours?"
}'
```
