import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import router
from src.utils.helpers import load_config, logger

config = load_config()

app = FastAPI(
    title="RAG SaaS — AI Customer Support Solution",
    description="""
## Enterprise RAG Engine for AI Customer Support

Powered by:
- **Ingestion**: Multi-file PDF & Text Loader
- **Chunking**: Overlapping Paragraph & Text Splitter
- **Embeddings**: `paraphrase-multilingual-MiniLM-L12-v2` (Bengali & English)
- **Vector DB**: ChromaDB Persistent Vector Store
- **LLM Integration**: Google Gemini AI
""",
    version="4.0.0",
)

# Enable CORS for SaaS frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Router
app.include_router(router)


@app.get("/", tags=["Health"])
async def root():
    return {
        "status": "online",
        "service": "RAG SaaS Engine",
        "version": app.version,
        "docs_url": "/docs"
    }


if __name__ == "__main__":
    host = config.get("server", {}).get("host", "0.0.0.0")
    port = config.get("server", {}).get("port", 8000)
    logger.info(f"Starting RAG SaaS Server at http://{host}:{port}")
    uvicorn.run("main:app", host=host, port=port, reload=True)