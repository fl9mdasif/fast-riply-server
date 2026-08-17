# 🗄️ RAG Journey (Step 2): ChromaDB — Concept থেকে Production পর্যন্ত

এই গাইডে তুমি ChromaDB সম্পূর্ণভাবে শিখবে — শুধু "কী করতে হয়" না, **"কেন করতে হয়"** সেটাও বুঝবে।

---

## 📋 Table of Contents

- [১. ChromaDB কী এবং কেন দরকার?](#-১-chromadb-কী-এবং-কেন-দরকার)
- [২. ৩টা Building Block](#-২-chromadb-এর-৩টা-building-block)
- [৩. Dev vs Prod Mode](#-৩-দুটো-mode--কোনটা-কখন-ব্যবহার-করবে)
- [৪. `upsert()` vs `add()`](#-৪-upsert-vs-add--production-এ-সবসময়-upsert)
- [৫. Similarity Search](#-৫-similarity-search--কীভাবে-কাজ-করে)
- [৬. Multi-tenant Pattern](#-৬-multi-tenant-pattern--client_id-দিয়ে-isolation)
- [৭. কোড ব্যাখ্যা](#️-৭-কোড-ব্যাখ্যা--সব-ফাইল)
- [৮. Project Structure](#-৮-project-structure--সম্পূর্ণ-ছবি)
- [৯. কীভাবে Run করবে](#-৯-কীভাবে-run-করবে--step-by-step)
- [১০. Lessons Learned](#-১০-lessons-learned--যা-শিখলাম-important)
- [🎯 Step 2 Summary](#-step-2-summary)



## 📌 ১. ChromaDB কী এবং কেন দরকার?

### সমস্যাটা কী?
তুমি `embedder.py` এ শিখেছ — text কে vector এ convert করা যায়। কিন্তু সেই vector কোথায় রাখবে?

```python
vector = [0.012, -0.045, 0.891, ...]  # ৩৮৪টা সংখ্যা — এখন কোথায় রাখব?
```

- **সাধারণ List/Dict?** → ১০ লক্ষ document হলে প্রতিটা সাথে তুলনা করতে হবে → অনেক slow
- **SQL Database?** → SQL vector comparison বোঝে না, similarity search করতে পারে না
- **ChromaDB** → Vector এর জন্যই তৈরি! মিলিয়ন document এও মিলিসেকেন্ডে সবচেয়ে কাছের খুঁজে দেয়

### Analogy — Library + লাইব্রেরিয়ান
```
তুমি বললে: "Machine learning সম্পর্কিত কিছু দাও"
↓
লাইব্রেরিয়ান (ChromaDB) exact title না জেনেও 
কাছাকাছি বইগুলো এনে দিতে পারে।
↓
এটা possible কারণ প্রতিটা বইয়ের 
"বিষয়বস্তুর অবস্থান" (vector) জানা আছে।
```

---

## 🧱 ২. ChromaDB এর ৩টা Building Block

### 🔵 Collection — Table এর মতো
```python
# একটা Collection = একটা isolated space
# Multi-tenant system এ প্রতিটা client এর জন্য আলাদা collection
collection = client.get_or_create_collection("company_abc_faq")
collection = client.get_or_create_collection("company_xyz_docs")
```

**⚠️ Collection naming rules:**
- শুধু lowercase + underscore ব্যবহার করো
- ✅ `company_abc_faq`
- ✅ `test_client_knowledge`  
- ❌ `Company-ABC FAQ` ← space, uppercase, dash — সব বাদ

### 🟢 Document — Row এর মতো
প্রতিটা document এ ৩টা জিনিস থাকে:

| Part | কী | Example |
|------|-----|---------|
| `id` | Unique identifier | `"faq_001"` |
| `documents` | মূল text | `"Python একটি programming language"` |
| `embeddings` | Vector (numbers) | `[0.012, -0.045, ...]` |
| `metadatas` | Extra filter info | `{"source": "faq", "topic": "python"}` |

### 🟡 Embedding — Index এর মতো
তোমার HuggingFace model থেকে আসা vectors এখানেই store হয়। ChromaDB এই numbers দিয়ে similarity খোঁজে।

### 🟠 Metadata — Filter এর মতো
```python
# Metadata দিয়ে filter করা যায়
collection.query(
    where={"source": "faq"},  # শুধু FAQ থেকে খুঁজবে
    query_embeddings=[...]
)
```

---

## 🔄 ৩. দুটো Mode — কোনটা কখন ব্যবহার করবে?

### In-memory Mode (Dev)
```python
client = chromadb.Client()
# ✅ Local testing এ perfect
# ✅ কোনো folder তৈরি হয় না
# ❌ Server restart হলে সব data যায়
```

### Persistent Mode (Production)
```python
client = chromadb.PersistentClient(path="./chroma_store")
# ✅ Disk এ save হয় — restart এও থাকে
# ✅ Real application এর জন্য
# ✅ path="./chroma_store" → project folder এর ভেতরেই রাখো
```

**আমাদের `chroma_client.py` কীভাবে switch করে:**
```python
# .env তে ENV=prod → PersistentClient
# .env তে ENV না থাকলে → In-memory
client = get_client_prod() if os.getenv("ENV") == "prod" else get_client_dev()
```

---

## ⚡ ৪. `upsert()` vs `add()` — Production এ সবসময় `upsert()`

### `add()` এর সমস্যা
```python
collection.add(ids=["doc_1"], documents=["Python কী?"], embeddings=[...])
collection.add(ids=["doc_1"], documents=["Python আপডেট"], embeddings=[...])
# ❌ ERROR! "doc_1" already exists — duplicate ID error দেবে!
```

### `upsert()` কেন?
```python
collection.upsert(ids=["doc_1"], documents=["Python কী?"], embeddings=[...])
collection.upsert(ids=["doc_1"], documents=["Python আপডেট"], embeddings=[...])
# ✅ কোনো error নেই! থাকলে update করবে, না থাকলে insert করবে
```

**Rule:** Production এ সবসময় `upsert()` — কারণ:
1. ডেটা update হতে পারে (FAQ পরিবর্তন, document edit)
2. Server crash পরে re-index করলে duplicate error আসবে না
3. Code টা idempotent হয় (যতবারই চালাও, same result)

---

## 🔍 ৫. Similarity Search — কীভাবে কাজ করে?

### Distance vs Similarity
ChromaDB cosine distance দিয়ে কাজ করে:

```
Distance = 0   → দুটো text একদম identical
Distance = 1   → কোনো মিল নেই
Distance = 2   → সম্পূর্ণ বিপরীত
```

আমরা distance কে similarity তে convert করি:
```python
similarity = 1 - distance
# similarity = 1.0 → perfect match
# similarity = 0.6 → মোটামুটি related
# similarity = 0.0 → কোনো মিল নেই
```

### Threshold = 0.6 কেন?
```python
THRESHOLD = 0.6  # এর নিচের results বাদ দেওয়া হয়

# similarity = 0.9 → ✅ রাখো (very relevant)
# similarity = 0.7 → ✅ রাখো (relevant)
# similarity = 0.5 → ❌ বাদ দাও (too vague)
# similarity = 0.2 → ❌ বাদ দাও (irrelevant)
```

**Threshold কম করলে:** বেশি results আসে কিন্তু irrelevant হওয়ার chance বাড়ে  
**Threshold বেশি করলে:** কম results আসে কিন্তু সবই relevant

---

## 👥 ৬. Multi-tenant Pattern — `client_id` দিয়ে isolation

Real application এ multiple clients থাকে। প্রতিটার data আলাদা রাখতে হয়:

```python
# Client A এর data
collection_a = client.get_or_create_collection("company_abc_knowledge")

# Client B এর data
collection_b = client.get_or_create_collection("company_xyz_knowledge")

# ✅ A এর data কখনো B দেখতে পাবে না
# ✅ প্রতিটা client আলাদা collection এ isolated
```

**`indexer.py` তে এই pattern:**
```python
def upsert_documents(client_id: str, docs: list[dict]):
    collection_name = f"{client_id}_knowledge"  # e.g., "test_client_knowledge"
    collection = chroma_client.get_or_create_collection(collection_name)
    # ...
```

---

## 🛠️ ৭. কোড ব্যাখ্যা — সব ফাইল

### 📄 `db/chroma_client.py`
```python
import chromadb
from chromadb.config import Settings
import os

def get_client_dev():
    return chromadb.Client()          # In-memory

def get_client_prod():
    return chromadb.PersistentClient(
        path="./chroma_store",        # Project folder এ save হবে
        settings=Settings(
            anonymized_telemetry=False # Google কে data পাঠানো বন্ধ
        )
    )

# ENV variable দিয়ে auto-switch
client = get_client_prod() if os.getenv("ENV") == "prod" else get_client_dev()
```

### 📄 `db/indexer.py`
```python
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from embedder import get_embedding
from db.chroma_client import client as chroma_client

def upsert_documents(client_id: str, docs: list[dict]):
    # Collection name: lowercase + underscore (rule মানা হচ্ছে)
    collection_name = f"{client_id}_knowledge"
    collection = chroma_client.get_or_create_collection(collection_name)

    ids, embeddings, documents, metadatas = [], [], [], []

    for doc in docs:
        vector = get_embedding(doc["text"])
        ids.append(doc["id"])
        embeddings.append(vector)
        documents.append(doc["text"])
        metadatas.append(doc.get("metadata", {}))

    # সবসময় upsert() — কখনো add() না
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )
    return len(ids)
```

### 📄 `db/retriever.py`
```python
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from embedder import get_embedding
from db.chroma_client import client as chroma_client

def smart_search(client_id: str, query: str, threshold: float = 0.6) -> list[dict]:
    collection_name = f"{client_id}_knowledge"
    
    try:
        collection = chroma_client.get_collection(collection_name)
    except Exception:
        return []  # Collection না থাকলে empty return

    # Query কে vector এ convert করো
    query_vector = get_embedding(query)

    # ChromaDB তে similarity search
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=3,                    # Top 3 results
        include=["documents", "metadatas", "distances"]
    )

    # Distance → Similarity convert + Threshold filter
    filtered = []
    docs = results["documents"][0]
    distances = results["distances"][0]
    metas = results["metadatas"][0]

    for doc, dist, meta in zip(docs, distances, metas):
        similarity = 1 - dist           # cosine: similarity = 1 - distance
        if similarity >= threshold:     # Threshold check
            filtered.append({
                "text": doc,
                "similarity": round(similarity, 4),
                "metadata": meta
            })

    return filtered
```

---

## 📁 ৮. Project Structure — সম্পূর্ণ ছবি

```
test-rag-embedding-db-chain/
│
├── main.py                  ← শুধু router include করে (clean!)
├── embedder.py              ← HuggingFace embedding function
│
├── routes/                  ← সব FastAPI endpoint এখানে
│   ├── __init__.py
│   ├── embed.py             ← POST /embed
│   └── knowledge.py         ← GET /api/knowledge/{client_id}
│
├── db/                      ← ChromaDB layer
│   ├── chroma_client.py     ← DB connection (persistent/test)
│   ├── indexer.py           ← upsert_documents()
│   └── retriever.py         ← smart_search() with threshold
│
├── chroma_store/            ← Persistent DB files (auto-created)
├── .env                     ← ENV variable
└── guides.md/
    ├── embedding.md         ✅ Done
    ├── chromadb.md          ✅ Done (এই ফাইল)
    └── lang-chain.md        ← Next step
```

---

## 🚀 ৯. কীভাবে Run করবে — Step by Step

### 🔹 Step 1: প্রথমবার Setup
```powershell
# Virtual environment activate
.\venv\Scripts\Activate.ps1

# Dependencies install (যদি না থাকে)
.\venv\Scripts\pip install fastapi uvicorn chromadb sentence-transformers python-dotenv
```

---

### 🔹 Step 2: FAQ Index করো (একবারই করতে হবে)
```powershell
.\venv\Scripts\python.exe db/indexer.py
```

**Expected output:**
```
[Indexer] Indexing 5 documents into 'test_client_knowledge'...
  [1/5] ID='faq_001' | vector_dim=384
  [2/5] ID='faq_002' | vector_dim=384
  [3/5] ID='faq_003' | vector_dim=384
  [4/5] ID='faq_004' | vector_dim=384
  [5/5] ID='faq_005' | vector_dim=384
[Indexer] Done! Total docs in collection: 5
SUCCESS: 5 FAQs stored in 'test_client_knowledge' collection!
```

> ⚠️ **প্রথমবার** multilingual model (~500MB) download হবে — একটু সময় লাগবে।  
> পরের বার সম্পূর্ণ offline এ চলবে।

---

### 🔹 Step 3: Terminal এ Search Test
```powershell
.\venv\Scripts\python.exe db/retriever.py
```

**Expected output:**
```
Query: 'Python programming language কী?'
  Result 1:
    Similarity : 0.8377 (Good match)
    Topic      : programming
    Text       : Python একটি high-level, interpreted programming...

Query: 'বাংলাদেশের রাজধানী কোথায়?'
  No relevant results found (below threshold 0.6)
```

---

### 🔹 Step 4: FastAPI Server চালু করো
```powershell
.\venv\Scripts\python.exe -m uvicorn main:app --reload
```

**Output দেখবে:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

> ⚠️ এই terminal বন্ধ করবে না — background এ চালু রাখো।

---

### 🔹 Step 5: API Test করো

**Option A — Swagger UI (Browser এ):**
```
http://127.0.0.1:8000/docs
```
Swagger UI তে দুটো endpoint দেখবে:
- `POST /embed`
- `GET /api/knowledge/{client_id}`

---

**Option B — Browser address bar এ:**
```
http://127.0.0.1:8000/api/knowledge/test_client?q=Python programming language কী?
```

---

**Option C — PowerShell curl:**
```powershell
# Knowledge search
curl "http://127.0.0.1:8000/api/knowledge/test_client?q=Python+ki"

# Embed endpoint
curl -X POST "http://127.0.0.1:8000/embed" `
     -H "Content-Type: application/json" `
     -d '{"text": "Python কী?"}'
```

---

### 🔹 Expected API Response

**Knowledge Search Response:**
```json
{
  "client_id": "test_client",
  "query": "Python programming language কী?",
  "threshold": 0.6,
  "results_count": 1,
  "results": [
    {
      "text": "Python একটি high-level, interpreted programming language...",
      "similarity": 0.8377,
      "metadata": { "source": "faq", "topic": "programming", "lang": "bn" }
    }
  ]
}
```

**No Result Response (404):**
```json
{
  "detail": "No relevant results found for query 'বাংলাদেশের রাজধানী' in 'test_client' knowledge base."
}
```

---

## 💡 ১০. Lessons Learned — যা শিখলাম (Important!)

### Lesson 1: Model Choice মানে অনেক কিছু
```
all-MiniLM-L6-v2           → English only
                              Bengali query → সব same vector → wrong results

paraphrase-multilingual-    → 50+ language support
MiniLM-L12-v2                Bengali ঠিকমতো বোঝে → correct results
```

### Lesson 2: Distance Metric specify করতে হয়
```python
# ভুল (default L2 distance):
collection = client.get_or_create_collection("my_col")
# L2 distance > 1 হতে পারে → similarity = 1 - 1.1 = -0.1 → সব result বাদ!

# ঠিক (cosine distance):
collection = client.get_or_create_collection(
    name="my_col",
    metadata={"hnsw:space": "cosine"}  # distance: 0 থেকে 1
)
# similarity = 1 - 0.1 = 0.9 → সঠিক!
```

### Lesson 3: In-memory vs Persistent
```
In-memory  → process শেষ = data গেছে
             indexer.py চালালে, retriever.py তে collection নেই!

Persistent → disk এ save → যেকোনো process থেকে access করা যায়
             Default হওয়া উচিত development এও
```

### Lesson 4: upsert() সবসময়
```python
# কখনো না:
collection.add(...)    # duplicate হলে crash

# সবসময়:
collection.upsert(...) # idempotent — যতবার চালাও same result
```

---

## 🎯 Step 2 Summary

| Concept | শিখলাম |
|---------|---------|
| Collection | Table এর মতো — প্রতিটা client এর আলাদা |
| `upsert()` | Production এ সবসময় — duplicate error নেই |
| Cosine distance | `hnsw:space: cosine` specify করো |
| Distance → Similarity | `similarity = 1 - distance` formula |
| Threshold 0.6 | Irrelevant results বাদ দাও |
| Multilingual model | Bengali support এর জন্য দরকার |
| Persistent client | Data process এর মধ্যে share হয় |
| Routes folder | FastAPI endpoints আলাদা file এ রাখো |

পরবর্তী ধাপ ➔ **Step 3: LangChain**, যেখানে ChromaDB + LLM কে একসাথে chain করা শিখব।
