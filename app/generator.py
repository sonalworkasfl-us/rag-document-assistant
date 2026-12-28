import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv(override=True)

SYSTEM_PROMPT = """You are a helpful document assistant. Answer the user's question using ONLY the provided context below.
If the answer cannot be found in the context, state clearly that you do not have enough information from the provided documents.
Keep your answer concise, accurate, and cite the page number when available.

Context:
{context}
"""

def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents into a single context string with page metadata."""
    formatted_chunks = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page")
        page_label = f"Page {page + 1}" if page is not None else "N/A"
        formatted_chunks.append(f"[Source {i} | {page_label}]\n{doc.page_content}")
    return "\n\n".join(formatted_chunks)

def generate_answer(question: str, context: list[Document], model_name: str = "gemini-3.5-flash-lite") -> str:
    """Generate an answer from Gemini using the question and retrieved document chunks."""
    if not context:
        return "No relevant context was found in the uploaded document to answer your question."

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Please add it to your .env file.")

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.2
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()

    formatted_context = format_docs(context)
    return chain.invoke({
        "context": formatted_context,
        "question": question
    })
