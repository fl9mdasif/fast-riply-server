import os
from typing import Dict, Any
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from src.retrieval.retriever import Retriever
from src.prompts.prompt_templates import get_prompt_template
from src.utils.helpers import load_config, logger

load_dotenv()

config = load_config().get("llm", {})
MODEL_NAME = config.get("model", "gemini-2.5-flash")


class LLMClient:
    """
    Handles LLM interactions and full RAG pipeline execution.
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or MODEL_NAME
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logger.warning("GEMINI_API_KEY is not set in .env! RAG LLM responses will fail.")
        
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=api_key
        )
        self.prompt = get_prompt_template()

    def generate_rag_response(self, question: str, client_id: str = "default_client", threshold: float = None) -> Dict[str, Any]:
        """
        Executes complete RAG flow: Question -> Retrieval -> Prompt Formatting -> LLM -> Answer
        """
        # Step 1: Retrieve relevant context chunks from ChromaDB
        search_results = Retriever.search(client_id=client_id, query=question, threshold=threshold)

        if not search_results:
            return {
                "answer": "এই বিষয়ে আমার knowledge base-এ কোনো তথ্য পাওয়া যায়নি।",
                "sources": [],
                "retrieved_count": 0
            }

        # Step 2: Combine contexts
        context_str = "\n\n".join([f"[Source: {r['metadata'].get('source', 'N/A')}]\n{r['text']}" for r in search_results])

        # Step 3: Format Prompt
        filled_prompt = self.prompt.format(
            context=context_str,
            question=question
        )

        # Step 4: Invoke LLM
        try:
            response = self.llm.invoke(filled_prompt)
            answer_text = response.content
        except Exception as e:
            logger.error(f"Error calling LLM: {e}")
            answer_text = f"LLM Generation Error: {str(e)}"

        # Step 5: Format sources summary
        sources = [
            {
                "text_snippet": r["text"][:150] + ("..." if len(r["text"]) > 150 else ""),
                "similarity": r["similarity"],
                "source": r["metadata"].get("source", "unknown"),
                "page": r["metadata"].get("page", 1)
            }
            for r in search_results
        ]

        return {
            "answer": answer_text,
            "sources": sources,
            "retrieved_count": len(search_results)
        }
