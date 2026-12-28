import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

load_dotenv(override=True)

def get_embedding_model(model_name: str = "gemini-embedding-001"):
    """Initialize and return the Google Gemini embedding model."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Please add it to your .env file.")
    return GoogleGenerativeAIEmbeddings(model=model_name, google_api_key=api_key)

def create_vector_store(chunks: list[Document], save_path: str = "vectorstore/faiss_index"):
    """Create a FAISS vector store from document chunks and return it."""
    embeddings = get_embedding_model()
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    vector_store.save_local(save_path)
    return vector_store
