from langchain_core.prompts import PromptTemplate

CUSTOMER_SUPPORT_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""তুমি একজন পেশাদার ও বিনয়ী AI Customer Support Assistant।
নিচে প্রদান করা Knowledge Context ব্যবহার করে ব্যবহারকারীর প্রশ্নের সঠিক উত্তর দাও।

নিয়মাবলী:
১. শুধুমাত্র নিচের Context-এ পাওয়া তথ্যের ভিত্তিতে উত্তর দাও।
২. Context-এ তথ্য না থাকলে বিনীতভাবে বলো যে তোমার কাছে এই তথ্যের সঠিক উত্তর নেই।
৩. কোনো ভুল বা মনগড়া (hallucinated) তথ্য উপস্থাপন করবে না।
৪. উত্তর সংক্ষিপ্ত, স্পষ্ট এবং সহজ ভাষায় লিখো।

Context:
{context}

Question: {question}

Answer:"""
)


def get_prompt_template(name: str = "default") -> PromptTemplate:
    """
    Returns the requested prompt template.
    """
    return CUSTOMER_SUPPORT_PROMPT
