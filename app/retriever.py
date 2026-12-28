from langchain_core.documents import Document

def retrieve_documents(vector_store, query: str, k: int = 4) -> list[Document]:
    """Retrieve the top-k most relevant document chunks from the vector store."""
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )
    return retriever.invoke(query)
