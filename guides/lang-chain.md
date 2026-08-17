# 🔗 RAG Journey (Step 3): LangChain — Concept থেকে Full RAG পর্যন্ত

এই গাইডে তুমি LangChain শিখবে — কীভাবে ChromaDB + LLM কে একসাথে chain করে একটা complete RAG pipeline বানানো যায়।

---

## 📋 Table of Contents

- [১. LangChain কী এবং কেন দরকার?](#-১-langchain-কী-এবং-কেন-দরকার)
- [২. ৩টা Core Concept](#-২-৩টা-core-concept)
- [৩. Step 1 — Basic LLM Call](#-৩-step-1--basic-llm-call)
- [৪. Step 2 — Prompt Template](#-৪-step-2--prompt-template)
- [৫. Step 3 — ChromaDB থেকে Real Context](#-৫-step-3--chromadb-থেকে-real-context)
- [৬. Step 4 — get_rag_answer() Full Function](#-৬-step-4--get_rag_answer-full-function)
- [৭. Step 5 — FastAPI Route](#-৭-step-5--fastapi-route)
- [৮. কীভাবে Test করবে](#-৮-কীভাবে-test-করবে)
- [৯. Lessons Learned](#-৯-lessons-learned)
- [🎯 Step 3 Summary](#-step-3-summary)

---

## 📌 ১. LangChain কী এবং কেন দরকার?

### সমস্যাটা কী?

Step 1 ও Step 2 এ তুমি manually করেছিলে:

```python
# তুমি নিজে প্রতিটা step আলাদাভাবে লিখেছিলে:
vector   = get_embedding(query)           # Step 1
results  = chromadb.query(vector)         # Step 2
prompt   = f"Context: {results}\n{query}" # নিজে বানাও
response = gemini.generate(prompt)        # API call
```

এটা কাজ করে, কিন্তু:
- প্রতিটা project এ একই code বারবার লিখতে হয়
- Error handling আলাদা করতে হয়
- Prompt management messy হয়

### LangChain কী করে?

LangChain এই সব common pattern কে **reusable building blocks** এ ভাগ করে দেয়।

```
তুমি আগে:                    LangChain এ:
4টা আলাদা step          →    একটা chain = সব একসাথে
Prompt নিজে বানাও       →    PromptTemplate
Gemini নিজে call করো   →    ChatGoogleGenerativeAI wrapper
```

### Analogy:

```
তুমি রান্না করছ:

Without LangChain:           With LangChain:
চুলা জ্বালাও                 Ready-made kitchen
পানি গরম করো           →    তুমি শুধু ingredients দাও
পাত্র বসাও                   বাকি সব automatic
নুন দাও
...
```

---

## 🧱 ২. ৩টা Core Concept

### Concept 1: LLM Wrapper
```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
response = llm.invoke("প্রশ্ন")
print(response.content)  # ← actual text এখানে
```

`llm` object = তোমার AI brain। যেকোনো জায়গা থেকে call করা যায়।

---

### Concept 2: PromptTemplate
```python
from langchain_core.prompts import PromptTemplate

template = """Context: {context}
Question: {question}
Answer:"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=template,
)

# Variable fill করো
filled = prompt.format(context="...", question="RAG কী?")
```

**কেন দরকার?**
- `{context}` = ChromaDB থেকে আসবে (dynamic)
- `{question}` = User দেবে (dynamic)
- Template একবার লিখো, বারবার reuse করো

---

### Concept 3: Chain
```
Input → LLM → Output        (Basic Chain)
Input → Retriever → Prompt → LLM → Output  (RAG Chain)
```

এই project এ আমরা manually chain করেছি `get_rag_answer()` এ। LangChain এর built-in chain ও আছে (পরে শিখবে)।

---

## 💻 ৩. Step 1 — Basic LLM Call

প্রথমে শুধু LLM কে সরাসরি call করতে শেখো:

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
)

response = llm.invoke("RAG কী? এক প্যারায় বলো।")
print(response.content)
```

**যা শিখলাম:**
- `ChatGoogleGenerativeAI` = LangChain এর Gemini wrapper
- `.invoke()` = message পাঠাও, `AIMessage` object পাও
- `.content` = actual text

---

## 📝 ৪. Step 2 — Prompt Template

Static question নয়, dynamic template ব্যবহার করো:

```python
from langchain_core.prompts import PromptTemplate

template = """তুমি একজন helpful assistant, name: miki।
নিচের context ব্যবহার করে শুধুমাত্র question এর উত্তর দাও।
Context এর বাইরে কিছু জানলেও বলবে না।

Context:
{context}

Question: {question}

Answer:"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=template,
)

# Template এ value ভরো
filled_prompt = prompt.format(
    context="RAG মানে Retrieval-Augmented Generation।",
    question="RAG কীভাবে কাজ করে?",
)

# LLM এ পাঠাও
response = llm.invoke(filled_prompt)
print(response.content)
```

**যা শিখলাম:**
- `{variable}` = placeholder, পরে `.format()` দিয়ে fill হয়
- `input_variables` = template এ কোন কোন variable আছে তার list
- LLM context এর বাইরে যাবে না — prompt এ clearly বলে দিলাম

---

## 🗄️ ৫. Step 3 — ChromaDB থেকে Real Context

Hardcoded context বাদ, এবার real data:

```python
from db.retriever import smart_search

question = "what is RAG?"

# ChromaDB থেকে relevant docs আনো
results = smart_search(client_id="test_client", query=question)

# Results কে একটা context string এ convert করো
context = "\n\n".join([r["text"] for r in results])

print(context)  # এটাই {context} এ যাবে
```

**Flow:**
```
question → smart_search() → [{text, similarity, metadata}, ...]
                                    ↓
                         "\n\n".join([r["text"] for r in results])
                                    ↓
                              একটা context string
```

---

## ⚙️ ৬. Step 4 — get_rag_answer() Full Function

সব step এক function এ:

```python
def get_rag_answer(question: str, client_id: str = "test_client") -> dict:
    # Step A: ChromaDB থেকে context আনো
    results = smart_search(client_id=client_id, query=question)

    if not results:
        return {
            "answer": "এই বিষয়ে আমার knowledge base এ কোনো তথ্য নেই।",
            "sources": [],
        }

    # Step B: Context তৈরি করো
    context = "\n\n".join([r["text"] for r in results])

    # Step C: Prompt fill করো
    filled_prompt = prompt.format(context=context, question=question)

    # Step D: LLM call করো
    response = llm.invoke(filled_prompt)

    # Step E: Return
    return {
        "answer": response.content,
        "sources": [
            {
                "text": r["text"][:100] + "...",
                "similarity": r["similarity"],
                "topic": r["metadata"].get("topic"),
            }
            for r in results
        ],
    }
```

**কেন function?**
- API এটাকে call করবে
- Question API থেকে আসবে, hardcoded না
- Return value JSON হিসেবে serve হবে

---

## 🚀 ৭. Step 5 — FastAPI Route

```python
# routes/rag.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from rag_chain import get_rag_answer

router = APIRouter(prefix="/api/rag", tags=["RAG Chain"])

class QuestionRequest(BaseModel):
    question: str

@router.post("/{client_id}")
async def rag_answer(client_id: str, body: QuestionRequest):
    result = get_rag_answer(
        question=body.question,
        client_id=client_id,
    )
    return result
```

**Full flow:**
```
POST /api/rag/test_client
  { "question": "what is RAG?" }
         ↓
    routes/rag.py           ← HTTP layer
         ↓
  get_rag_answer()          ← rag_chain.py
         ↓
   smart_search()           ← db/retriever.py
         ↓
     ChromaDB               ← chroma_store/
         ↓
   context তৈরি
         ↓
  prompt.format()           ← PromptTemplate
         ↓
   llm.invoke()             ← Gemini
         ↓
  { "answer": "...",
    "sources": [...] }
```

---

## 🧪 ৮. কীভাবে Test করবে

### Terminal এ (direct):
```powershell
.\venv\Scripts\python.exe rag_chain.py
```

### Server চালু করে:
```powershell
.\venv\Scripts\python.exe -m uvicorn main:app --reload
```

### Swagger UI:
```
http://127.0.0.1:8000/docs
→ POST /api/rag/{client_id}
→ client_id: test_client     ← শুধু এটুকু, _knowledge যোগ করো না!
→ { "question": "what is RAG?" }
```

### curl:
```powershell
curl -X POST "http://127.0.0.1:8000/api/rag/test_client" `
     -H "Content-Type: application/json" `
     -d '{"question": "what is RAG?"}'
```

---

## 💡 ৯. Lessons Learned

### Lesson 1: Import path LangChain 1.x এ বদলেছে
```python
# পুরনো (0.x):
from langchain.prompts import PromptTemplate      ❌

# নতুন (1.x):
from langchain_core.prompts import PromptTemplate ✅
```

### Lesson 2: client_id ≠ collection name
```python
# API তে দাও:      test_client
# smart_search ভেতরে বানায়: test_client + "_knowledge"
# = test_client_knowledge ✅

# ভুল:
POST /api/rag/test_client_knowledge  ← "_knowledge" দুইবার হবে ❌
POST /api/rag/test_client            ✅
```

### Lesson 3: LLM শুধু context থেকেই বলে
```
Prompt এ clearly বলেছি:
  "Context এর বাইরে কিছু জানলেও বলবে না।"

→ Knowledge base এ না থাকলে: "কোনো তথ্য নেই।"
→ Hallucination prevent হয় ✅
```

### Lesson 4: Function হিসেবে রাখো, script হিসেবে না
```python
# ❌ Script (API call করতে পারে না):
question = "what is RAG?"
result = smart_search(...)

# ✅ Function (API call করতে পারে):
def get_rag_answer(question: str, client_id: str) -> dict:
    result = smart_search(...)
    return result
```

---

## 🎯 Step 3 Summary

| Concept | শিখলাম |
|---------|---------|
| `ChatGoogleGenerativeAI` | LangChain এর Gemini wrapper |
| `PromptTemplate` | Dynamic prompt — `{variable}` দিয়ে |
| `llm.invoke()` | LLM কে message পাঠাও |
| `response.content` | LLM এর actual text reply |
| `get_rag_answer()` | সব step এক function এ |
| Client ID convention | `test_client` → `test_client_knowledge` |
| Context grounding | Prompt এ context দিলে hallucination কমে |

**পরবর্তী ধাপ ➔** নিজের documents দিয়ে knowledge base বানাও এবং real queries test করো।
