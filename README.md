<div align="center">

# 🤖 RAG Document Assistant

**An AI-powered PDF Question-Answering assistant built with Retrieval-Augmented Generation (RAG) for accurate, source-cited answers.**

<a href="https://python.org">
  <img src="./assets/python.svg" alt="Python" width="40" height="40">
</a>
<a href="https://langchain.com">
  <img src="./assets/langchain.svg" alt="LangChain" width="40" height="40">
</a>
<a href="https://google.com">
  <img src="./assets/googlegemini.svg" alt="Google Gemini" width="40" height="40">
</a>
<a href="https://streamlit.io">
  <img src="./assets/streamlit.svg" alt="Streamlit IO" width="40" height="40">
</a>
| FAISS Vector Store
</div>

---

## 🌟 Overview

**RAG Document Assistant** lets you upload any PDF and chat with its contents in real time. Instead of relying on general training knowledge, it indexes your document into a local **FAISS** vector store and uses **Google Gemini** to generate answers strictly grounded in retrieved text—complete with expandable **page-level source citations**.

---

## 🔄 System Architecture

```mermaid
flowchart LR
    A[📄 Upload PDF] --> B[✂️ PyMuPDF & Chunking]
    B --> C[🧠 Gemini Embeddings<br/>gemini-embedding-001]
    C --> D[(🗄️ FAISS Vector Store)]
    E[💬 User Question] --> F[🔍 Top-K Similarity Search]
    D --> F
    F --> G[✨ Gemini LLM<br/>gemini-3.5-flash-lite]
    G --> H[✅ Cited Answer + Sources]
```

---

## ✨ Key Highlights

| Feature | Description |
| :--- | :--- |
| 📄 **Fast PDF Parsing** | Extracts text page-by-page via **PyMuPDF (`fitz`)** and splits content into context-preserving overlapping chunks. |
| 🧠 **Semantic Vector Search** | Converts text chunks into dense embeddings using **`gemini-embedding-001`** and indexes them locally with **FAISS**. |
| 🛡️ **Anti-Hallucination Guardrails** | Enforces strict system prompting so **`gemini-3.5-flash-lite`** answers *only* from retrieved document context. |
| 📚 **Transparent Citations** | Every response includes an expandable **Retrieved Sources** panel showing the exact chunks and page numbers used. |

---

## 📁 Project Structure

```text
RAG-DOCUMENT/
├── 📂 app/
│   ├── __init__.py        # Package initializer
│   ├── main.py            # Streamlit UI, sidebar upload, & session chat state
│   ├── ingestion.py       # PDF text extraction & recursive character splitting
│   ├── embedding.py       # Gemini embedding client & FAISS index creation
│   ├── retriever.py       # Top-k similarity search retriever
│   └── generator.py       # Grounded prompt builder & Gemini response generator
├── 📄 .env                # Local API key storage (excluded from Git)
├── 📄 .gitignore          # Ignores .env, venv/, __pycache__/, and vectorstore/
├── 📄 requirements.txt    # Python package dependencies
└── 📄 README.md           # Project documentation
```

---

## 🚀 Quick Start

### 1️⃣ Clone & Navigate
```bash
git clone https://github.com/sonalworkasfl-us/rag-document-assistant.git
cd rag-document-assistant
```

### 2️⃣ Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3️⃣ Configure Your Gemini API Key
Generate a free key at **[Google AI Studio](https://google.com)** and add it to a `.env` file in the root folder:
```bash
echo 'GOOGLE_API_KEY="your-gemini-api-key-here"' > .env
```

### 4️⃣ Launch the App
```bash
python -m streamlit run app/main.py
```
> 🌐 Open **`http://localhost:8501`** in your browser, upload a PDF in the sidebar, click **Process Document**, and start chatting!

---

## 🧪 Evaluation & Hallucination Testing

To ensure high retrieval precision and verify that the model does not fabricate information, the system was validated using the built-in **📚 Retrieved Sources** inspector across four benchmark tests:

| Status | Test Scenario | What It Validates | Method & Pass Criteria |
| :---: | :--- | :--- | :--- |
| ✅ | **Out-of-Scope Query** | **Hallucination Prevention** | Asked questions unrelated to the PDF (e.g., *"What is the company's 2030 revenue?"*). **Pass:** Model explicitly states the document lacks this information instead of guessing. |
| ✅ | **Needle-in-a-Haystack** | **Retrieval Precision** | Queried specific dates, metrics, and clauses buried mid-document. **Pass:** Exact source chunk and page number appear in *Retrieved Sources* and match the answer. |
| ✅ | **Paraphrased Query** | **Semantic Understanding** | Asked questions using synonyms absent from the literal PDF text. **Pass:** Vector similarity still retrieves the relevant context and summarizes accurately. |
| ✅ | **False Premise Prompt** | **Context Faithfulness** | Asked leading questions contradicting the text (e.g., *"Why did the author recommend canceling?"*). **Pass:** Model refutes the false premise using retrieved evidence. |

<details>
<summary><b>🔮 Planned Evaluation Roadmap (Click to expand)</b></summary>

* **Similarity Score Thresholding:** Filter low-confidence chunks in `retriever.py` via `similarity_search_with_relevance_scores` before LLM generation.
* **Automated RAG Triad Benchmarking:** Integrate **RAGAS** / **DeepEval** to score *Context Precision*, *Faithfulness*, and *Answer Relevance* programmatically.

</details>
