"""
Document Ingestion Module
-------------------------
Handles PDF text extraction and document chunking
for the RAG Document Assistant.
"""

import logging

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# Logging Configuration
# --------------------------------------------------

logger = logging.getLogger(__name__)


# --------------------------------------------------
# PDF Loading
# --------------------------------------------------

def load_pdf(uploaded_file) -> list[Document]:
    """
    Extract text from a Streamlit-uploaded PDF.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        List of LangChain Document objects, one per
        non-empty PDF page.

    Raises:
        ValueError: If the PDF is empty or contains
                    no extractable text.
    """

    if uploaded_file is None:
        raise ValueError("No PDF file was uploaded.")

    documents = []

    try:
        pdf_bytes = uploaded_file.getvalue()

        if not pdf_bytes:
            raise ValueError("The uploaded PDF is empty.")

        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:

            for page_number, page in enumerate(pdf):

                text = page.get_text("text").strip()

                if not text:
                    logger.warning(
                        "No extractable text on page %s",
                        page_number + 1
                    )
                    continue

                document = Document(
                    page_content=text,
                    metadata={
                        "source": uploaded_file.name,
                        "page": page_number
                    }
                )

                documents.append(document)

        if not documents:
            raise ValueError(
                "No extractable text found in the PDF. "
                "Scanned PDFs may require OCR."
            )

        logger.info(
            "Successfully extracted text from %s pages",
            len(documents)
        )

        return documents

    except Exception:
        logger.exception("PDF ingestion failed")
        raise


# --------------------------------------------------
# Document Chunking
# --------------------------------------------------

def chunk_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[Document]:
    """
    Split documents into smaller overlapping chunks.

    Args:
        documents: List of LangChain Document objects.
        chunk_size: Maximum chunk length in characters.
        chunk_overlap: Number of overlapping characters.

    Returns:
        List of chunked Document objects.
    """

    if not documents:
        raise ValueError("No documents provided for chunking.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative "
            "and smaller than chunk_size."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    # Add chunk identifiers while preserving metadata
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    logger.info(
        "Created %s chunks from %s documents",
        len(chunks),
        len(documents)
    )

    return chunks