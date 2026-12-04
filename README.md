# 🍳 Document Q&A RAG Agent — Recipe Generator

A fully-featured **Retrieval-Augmented Generation (RAG)** chatbot for recipe documents, powered by **IBM WatsonX AI**, **LangChain**, and **FAISS**, with a beautiful **Streamlit** interface.

---

## ✨ Features

| Feature | Detail |
|---|---|
| 📄 Multi-format ingestion | PDF, TXT, DOCX |
| 🔍 Semantic search | FAISS + sentence-transformers embeddings |
| 🤖 LLM | IBM WatsonX (Granite 13B, Llama 3, Mixtral) |
| 💬 Conversational UI | Chat history, source citations |
| ⚙️ Tunable | Temperature, top-k, chunk size all adjustable from the UI |
| 🧪 Sample recipes | 3 built-in recipe books (Italian, Indian, Baking) |

---

## 🚀 Quick Start

### 1. Clone / navigate to the project
```bash
cd recipe-rag-agent
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

---

## 🔑 Credentials

Your WatsonX credentials are pre-filled in the sidebar but can be changed at any time:

| Field | Value |
|---|---|
| API Key | `eD7BZlgfbCeFz5S2kr9LqyjfRfFgAS9p2WuqpPwkL_-O` |
| Project ID | `d55de337-5c21-4c56-9e7d-b58c2f93f3a2` |
| Endpoint | `https://us-south.ml.cloud.ibm.com` |

---

## 🗂️ Project Structure

```
recipe-rag-agent/
├── app.py                  # Streamlit UI (tabs: Upload, Chat, About)
├── rag_backend.py          # RAG pipeline (loader → splitter → FAISS → WatsonX)
├── requirements.txt        # All Python dependencies
├── .streamlit/
│   └── config.toml         # Streamlit theme
└── sample_recipes/
    ├── italian_recipes.txt
    ├── indian_recipes.txt
    └── baking_recipes.txt
```

---

## 🔬 RAG Pipeline

```
Documents (PDF/TXT/DOCX)
      │
      ▼
Document Loaders (LangChain)
      │
      ▼
RecursiveCharacterTextSplitter
      │
      ▼
HuggingFace Embeddings (all-MiniLM-L6-v2)
      │
      ▼
FAISS Vector Store  ◄──── user question (embedded at query time)
      │   top-k chunks
      ▼
RetrievalQA Chain (LangChain)
      │
      ▼
IBM WatsonX LLM (Granite / Llama / Mixtral)
      │
      ▼
Answer + Source Citations
```

---

## 💡 Tips

- Use **Chunk Size 500–700** for recipe documents.
- Increase **Top-K** (5–8) if answers feel incomplete.
- Lower **Temperature (≤ 0.3)** for factual ingredient/step answers.
- Raise **Temperature (0.6–0.8)** for creative recipe generation.
- The first run will download the embedding model (~90 MB) automatically.

---

## 📦 Key Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web UI |
| `ibm-watsonx-ai` | WatsonX Python SDK |
| `langchain-ibm` | LangChain ↔ WatsonX bridge |
| `langchain` | RAG orchestration |
| `faiss-cpu` | Vector similarity search |
| `sentence-transformers` | Local embeddings |
| `PyPDF2` / `pdfplumber` | PDF parsing |
| `python-docx` | DOCX parsing |
