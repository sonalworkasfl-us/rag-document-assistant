"""
RAG Document Assistant
----------------------
Streamlit application for PDF-based question answering.
"""

import streamlit as st

from app.ingestion import load_pdf, chunk_documents
from app.embeddings import create_vector_store
from app.retriever import retrieve_documents
from app.generator import generate_answer


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Document Assistant")
st.write("Upload a PDF and ask questions about its content.")


# --------------------------------------------------
# Session State Initialization
# --------------------------------------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Sidebar - Document Upload
# --------------------------------------------------

with st.sidebar:

    st.header("📄 Document Upload")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if st.button("Process Document"):

        if uploaded_file is None:
            st.warning("Please upload a PDF first.")

        else:
            try:
                with st.spinner("Processing document..."):

                    # Step 1: Load PDF
                    documents = load_pdf(uploaded_file)

                    # Step 2: Split into chunks
                    chunks = chunk_documents(documents)

                    # Step 3: Create vector embeddings
                    vector_store = create_vector_store(chunks)

                    # Save vector store in session
                    st.session_state.vector_store = vector_store

                    # Reset previous conversation
                    st.session_state.messages = []

                st.success("Document processed successfully!")

            except Exception as error:
                st.error(f"Document processing failed: {error}")


# --------------------------------------------------
# Display Chat History
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# User Question
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your document..."
)

if question:

    # Display user question
    st.chat_message("user").markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    if st.session_state.vector_store is None:

        answer = "Please upload and process a PDF first."

    else:

        try:
            with st.spinner("Generating answer..."):

                # Retrieve relevant chunks
                relevant_docs = retrieve_documents(
                    vector_store=st.session_state.vector_store,
                    query=question
                )

                # Generate LLM response
                answer = generate_answer(
                    question=question,
                    context=relevant_docs
                )

        except Exception as error:
            answer = f"Unable to generate answer: {error}"

    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(answer)

        if (
            st.session_state.vector_store is not None
            and "relevant_docs" in locals()
            and relevant_docs
        ):
            with st.expander("📚 Retrieved Sources"):

                for index, doc in enumerate(relevant_docs, 1):

                    page = doc.metadata.get("page")

                    st.markdown(f"*Source {index}*")

                    if page is not None:
                        st.caption(f"Page {page + 1}")

                    st.write(doc.page_content)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })