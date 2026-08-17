# 🚀 RAG Journey (Step 1): Text Embedding Guide

স্বাগতম **RAG (Retrieval-Augmented Generation) Journey-এর Step 1**-এ! 
এই গাইডটিতে আমরা কীভাবে **Text Embedding** তৈরি করেছি, কেন Cloud API বাদ দিয়ে **Hugging Face (`sentence-transformers`)** বেছে নিয়েছি এবং কীভাবে এটি লোকালি সার্ভারে টেস্ট করব—তার একটি Step-by-Step বিস্তারিত বিবরণ দেওয়া হলো।

---

## 📋 Table of Contents

- [১. Embedding কী এবং কেন প্রয়োজন?](#-১-embedding-কী-এবং-কেন-প্রয়োজন)
- [২. OpenAI / Gemini API বাদ দিয়ে কেন Hugging Face?](#⚖️-২-openai--gemini-api-বাদ-দিয়ে-কেন-hugging-face-বেছে-নিলাম)
- [৩. ইনস্টলেশন ও সেটআপ](#🛠️-৩-step-by-step-ইনস্টলেশন-ও-সেটআপ)
- [৪. কোড ব্যাখ্যা — `embedder.py` & `main.py`](#💻-৪-কোড-ব্যাখ্যা-embedderpy--mainpy)
- [৫. সার্ভার চালানো এবং Swagger UI টেস্ট](#🚀-৫-সার্ভার-চালানো-এবং-swagger-ui-তে-টেস্ট-করা)
- [🎯 Step 1 Summary](#🎯-step-1-summary)

---

## 📌 ১. Embedding কী এবং কেন প্রয়োজন?

- **Concept:** কম্পিউটার সরাসরি মানুষের তৈরি টেক্সট (যেমন: "ঢাকা বাংলাদেশের রাজধানী") বুঝতে পারে না। সে বোঝে ম্যাথমেটিক্যাল সংখ্যা (Vectors)।
- **Embedding:** Embedding হলো একটি বিশেষ প্রক্রিয়া যার মাধ্যমে যেকোনো শব্দ, বাক্য বা প্যারাগ্রাফকে একটি ম্যাথমেটিক্যাল ভেক্টরে রূপান্তর করা হয় (যেমন: `[0.012, -0.045, 0.891, ...]`)।
- **Semantic Similarity:** অর্থগতভাবে কাছাকাছি থাকা শব্দগুলোর ভেক্টর পয়েন্টও গাণিতিকভাবে কাছাকাছি থাকে (যেমন: "আম" এবং "কাঁঠাল" ভেক্টর স্পেসে কাছাকাছি থাকবে, কিন্তু "ফ্রিজ" দূরে থাকবে)।

---

## ⚖️ ২. OpenAI / Gemini API বাদ দিয়ে কেন Hugging Face বেছে নিলাম?

আমরা শুরুতে OpenAI ও Gemini API দিয়ে চেষ্টা করেছিলাম, কিন্তু RAG শেখা ও ডেভেলপ করার জন্য **Hugging Face (`sentence-transformers`)** হলো সেরা পছন্দ। নিচে কারণগুলো দেওয়া হলো:

| বিষয় | Cloud API (OpenAI / Gemini) | Local Hugging Face (`sentence-transformers`) |
| :--- | :--- | :--- |
| **খরচ (Cost)** | OpenAI-তে ডলার পেমেন্ট করতে হয় | **১০০% ফ্রি (সম্পূর্ণ বিনামূল্যে)** |
| **নির্ভরশীলতা** | Model 404 Error, Quota limit, API Key সমস্যা | **কোনো API Key লাগে না, কোনো Error এর ভয় নেই** |
| **ইন্টারনেট (Internet)**| প্রতিবার API Call-এর জন্য ইন্টারনেট আবশ্যক | **১বার মডেল ডাউনলোড হলে সম্পূর্ণ Offline চলে** |
| **স্পিড (Speed)** | Network Latency থাকে | **লোকাল পিসির CPU/GPU-তে চোখের পলকে রান করে** |

---

## 🛠️ ৩. Step-by-Step ইনস্টলেশন ও সেটআপ

### Step A: প্রয়োজনীয় প্যাকেজ ইনস্টল করা
টার্মিনালে ভার্চুয়াল এনভায়রনমেন্টের ভেতরে নিচের প্যাকেজগুলো ইনস্টল করা হয়েছে:
```bash
.\venv\Scripts\python.exe -m pip install fastapi uvicorn sentence-transformers pydantic
```

---

## 💻 ৪. কোড ব্যাখ্যা (`embedder.py` & `main.py`)

কোড ক্লিন ও মডুলার রাখার জন্য এম্বেডিং জেনারেশনের লজিকটি আলাদা `embedder.py` ফাইলে রাখা হয়েছে এবং `main.py` থেকে তা কল করা হয়েছে।

### 📄 1. `embedder.py` (Embedding Module)
```python
from sentence_transformers import SentenceTransformer

# Hugging Face Local Embedding Model Initialization
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)


def get_embedding(text: str) -> list[float]:
    """
    Generates a 384-dimensional vector embedding for the input text using Hugging Face SentenceTransformer.
    """
    vector_np = model.encode(text)
    return vector_np.tolist()
```

### 📄 2. `main.py` (FastAPI Service)
```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from embedder import get_embedding, MODEL_NAME

# 1. FastAPI App তৈরি
app = FastAPI(
    title="Local Free Embedding API Service (Hugging Face)",
    description="Text কে 100% Free & Local Hugging Face (all-MiniLM-L6-v2) দিয়ে Vector-এ রূপান্তর করার মাইক্রোসার্ভিস"
)


# 2. Input Validation Request Model
class TextRequest(BaseModel):
    text: str

# 3. Output Response Model
class EmbeddingResponse(BaseModel):
    model: str
    dimension: int
    vector_sample: list[float]
    full_vector: list[float]


# 4. POST /embed Endpoint
@app.post("/embed", response_model=EmbeddingResponse)
async def generate_embedding(data: TextRequest):
    """
    যেকোনো Text কে Local Model দিয়ে 384-dimensional Vector-এ রূপান্তর করে।
    """
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        # embedder.py মডিউল থেকে get_embedding কল করা হচ্ছে
        vector = get_embedding(data.text)
        
        return EmbeddingResponse(
            model=f"{MODEL_NAME} (Hugging Face)",
            dimension=len(vector),            # 384 dimensions
            vector_sample=vector[:5],         # দেখার জন্য প্রথম ৫টি সংখ্যা
            full_vector=vector               # পুরো Vector Array
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

---

## 🚀 ৫. সার্ভার চালানো এবং Swagger UI-তে টেস্ট করা

### Step A: uvicorn সার্ভার চালু করা
টার্মিনালে এই কমান্ডটি দিয়ে সার্ভার চালু করতে হবে:
```powershell
.\venv\Scripts\python.exe -m uvicorn main:app --reload
```

> ⚠️ **মনে রাখবেন:** টার্মিনালে `INFO: Application startup complete.` দেখার পর টার্মিনালটি বন্ধ করবেন না বা `Ctrl+C` চাপবেন না। এটি ব্যাকগ্রাউন্ডে চালু রাখতে হবে।

### Step B: Swagger UI-তে টেস্ট করা
১. ব্রাউজারে যান: **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**
২. **`POST /embed`** এরিয়াতে ক্লিক করুন।
৩. **Try it out** বাটনে চাপ দিন।
৪. JSON Request Body-তে আপনার টেক্সট দিন:
   ```json
   {
     "text": "বাংলাদেশের রাজধানী ঢাকা"
   }
   ```
৫. **Execute** ক্লিক করুন। 

### Response দেখতে কেমন হবে:
- `model`: `"all-MiniLM-L6-v2 (Hugging Face)"`
- `dimension`: `384`
- `vector_sample`: `[-0.0451, 0.0812, 0.0123, -0.0911, 0.0345]`
- `full_vector`: 384টি সংখ্যার সম্পূর্ণ Array

---

## 🎯 Step 1 Summary
আপনি সফলভাবে আপনার পিসিতে **১০০% ফ্রি ও অফলাইন Text Embedding Service** চালু করেছেন! 

পরবর্তী ধাপ ➔ **Step 2: Vector Database (ChromaDB)**, যেখানে আমরা এই ভেক্টরগুলো সংরক্ষণ করা এবং সবচেয়ে কাছাকাছি ভেক্টর সার্চ করা শিখব।
