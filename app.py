import streamlit as st
import os
import tempfile
from pathlib import Path
from rag_backend import RecipeRAGAgent

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Recipe Q&A RAG Agent",
    page_icon="🍳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #fff8f0 0%, #ffecd2 100%);
    }

    /* Header */
    .main-header {
        background: linear-gradient(90deg, #e65c00, #f9d423);
        padding: 24px 32px;
        border-radius: 16px;
        margin-bottom: 24px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(230, 92, 0, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 1px 2px 4px rgba(0,0,0,0.2);
    }
    .main-header p {
        color: rgba(255,255,255,0.92);
        font-size: 1.05rem;
        margin: 8px 0 0 0;
    }

    /* Cards */
    .card {
        background: white;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 18px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.07);
        border-left: 5px solid #e65c00;
    }

    /* Answer box */
    .answer-box {
        background: #fff8f0;
        border: 1.5px solid #f9d423;
        border-radius: 12px;
        padding: 20px 24px;
        margin-top: 16px;
        font-size: 1.03rem;
        line-height: 1.75;
        color: #2d2d2d;
    }

    /* Source badge */
    .source-badge {
        display: inline-block;
        background: #e65c00;
        color: white;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.78rem;
        margin: 4px 4px 0 0;
        font-weight: 600;
    }

    /* Stats row */
    .stat-box {
        background: white;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
        box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    }
    .stat-number { font-size: 1.8rem; font-weight: 800; color: #e65c00; }
    .stat-label  { font-size: 0.82rem; color: #777; margin-top: 2px; }

    /* Sidebar */
    .css-1d391kg, [data-testid="stSidebar"] {
        background: #1a1a2e !important;
    }
    section[data-testid="stSidebar"] .stMarkdown { color: #eee; }

    /* Chat bubbles */
    .chat-user {
        background: #e65c00;
        color: white;
        border-radius: 14px 14px 2px 14px;
        padding: 10px 16px;
        margin: 8px 0 8px 60px;
        font-size: 0.97rem;
    }
    .chat-agent {
        background: white;
        border: 1.5px solid #f9d423;
        border-radius: 14px 14px 14px 2px;
        padding: 10px 16px;
        margin: 8px 60px 8px 0;
        font-size: 0.97rem;
        line-height: 1.65;
    }

    /* Divider */
    hr { border-color: #f0d9c0; }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ────────────────────────────────────────────────────────
if "agent" not in st.session_state:
    st.session_state.agent = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = False
if "doc_count" not in st.session_state:
    st.session_state.doc_count = 0
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🍳 Document Q&A RAG Agent</h1>
    <p>Upload your recipe documents and ask anything — powered by IBM WatsonX AI</p>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    # WatsonX credentials (pre-filled but editable)
    st.markdown("### 🔑 WatsonX Credentials")
    api_key = st.text_input(
        "API Key",
        value="eD7BZlgfbCeFz5S2kr9LqyjfRfFgAS9p2WuqpPwkL_-O",
        type="password",
        help="Your IBM WatsonX API key",
    )
    project_id = st.text_input(
        "Project ID",
        value="d55de337-5c21-4c56-9e7d-b58c2f93f3a2",
        help="Your IBM WatsonX project ID",
    )
    endpoint = st.text_input(
        "Endpoint URL",
        value="https://us-south.ml.cloud.ibm.com",
        help="WatsonX regional endpoint",
    )

    st.markdown("### 🤖 Model Settings")
    model_id = st.selectbox(
        "LLM Model",
        [
            "ibm/granite-13b-chat-v2",
            "ibm/granite-13b-instruct-v2",
            "meta-llama/llama-3-70b-instruct",
            "mistralai/mixtral-8x7b-instruct-v01",
        ],
        index=0,
    )
    max_tokens = st.slider("Max New Tokens", 256, 2048, 1024, 128)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.05)

    st.markdown("### 🔍 Retrieval Settings")
    top_k = st.slider("Top-K Documents", 1, 10, 4, 1)
    chunk_size = st.slider("Chunk Size (chars)", 300, 1200, 600, 100)
    chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 300, 100, 25)

    st.markdown("---")

    # Stats
    if st.session_state.docs_loaded:
        st.markdown("### 📊 Knowledge Base Stats")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-number">{st.session_state.doc_count}</div>
                <div class="stat-label">Documents</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="stat-box">
                <div class="stat-number">{st.session_state.chunk_count}</div>
                <div class="stat-label">Chunks</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()
    if st.button("♻️ Reset Knowledge Base", use_container_width=True):
        st.session_state.agent = None
        st.session_state.docs_loaded = False
        st.session_state.chat_history = []
        st.session_state.doc_count = 0
        st.session_state.chunk_count = 0
        st.rerun()

# ─── Main Area ────────────────────────────────────────────────────────────────
tab_upload, tab_chat, tab_about = st.tabs(["📂 Upload Documents", "💬 Q&A Chat", "ℹ️ About"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Upload
# ══════════════════════════════════════════════════════════════════════════════
with tab_upload:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📄 Upload Recipe Documents")
    st.markdown(
        "Supported formats: **PDF**, **TXT**, **DOCX**. "
        "You can upload multiple files at once."
    )

    uploaded_files = st.file_uploader(
        "Drop your recipe files here",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Also allow loading built-in sample recipes
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🧪 Or Use Sample Recipes")
    use_samples = st.checkbox("Load built-in sample recipe documents", value=False)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🚀 Build Knowledge Base", type="primary", use_container_width=True):
        if not api_key or not project_id:
            st.error("Please provide WatsonX API Key and Project ID in the sidebar.")
        elif not uploaded_files and not use_samples:
            st.warning("Please upload at least one document or enable sample recipes.")
        else:
            with st.spinner("⚙️  Building vector store & initialising RAG agent…"):
                try:
                    # Collect file paths
                    tmp_paths = []

                    if uploaded_files:
                        tmp_dir = tempfile.mkdtemp()
                        for uf in uploaded_files:
                            dest = os.path.join(tmp_dir, uf.name)
                            with open(dest, "wb") as f:
                                f.write(uf.getbuffer())
                            tmp_paths.append(dest)

                    if use_samples:
                        sample_dir = Path(__file__).parent / "sample_recipes"
                        if sample_dir.exists():
                            tmp_paths += [str(p) for p in sample_dir.glob("*.txt")]

                    agent = RecipeRAGAgent(
                        api_key=api_key,
                        project_id=project_id,
                        endpoint=endpoint,
                        model_id=model_id,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k_docs=top_k,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    n_chunks = agent.ingest_documents(tmp_paths)

                    st.session_state.agent = agent
                    st.session_state.docs_loaded = True
                    st.session_state.doc_count = len(tmp_paths)
                    st.session_state.chunk_count = n_chunks

                    st.success(
                        f"✅ Knowledge base ready! "
                        f"Indexed **{len(tmp_paths)} document(s)** into **{n_chunks} chunks**."
                    )
                except Exception as exc:
                    st.error(f"❌ Error building knowledge base: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Chat
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    if not st.session_state.docs_loaded:
        st.info("👈 Upload your recipe documents in the **Upload Documents** tab first, then come back here to chat.")
    else:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 💬 Ask Anything About Your Recipes")
        st.markdown(
            "Try: *'What ingredients are needed for Chicken Tikka Masala?'*, "
            "*'Give me a vegetarian pasta recipe'*, "
            "*'How long does it take to bake a chocolate cake?'*"
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # Render chat history
        for turn in st.session_state.chat_history:
            st.markdown(f'<div class="chat-user">🧑 {turn["question"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-agent">🤖 {turn["answer"]}</div>', unsafe_allow_html=True)
            if turn.get("sources"):
                src_html = "".join(
                    f'<span class="source-badge">📄 {s}</span>' for s in turn["sources"]
                )
                st.markdown(f"<small><b>Sources:</b> {src_html}</small>", unsafe_allow_html=True)
            st.markdown("---")

        # Input row
        with st.form("chat_form", clear_on_submit=True):
            col_q, col_btn = st.columns([5, 1])
            with col_q:
                question = st.text_input(
                    "Your question",
                    placeholder="e.g. How do I make a classic Italian pizza dough?",
                    label_visibility="collapsed",
                )
            with col_btn:
                submitted = st.form_submit_button("Send 🚀", use_container_width=True)

        if submitted and question.strip():
            with st.spinner("🔍 Searching knowledge base & generating answer…"):
                try:
                    result = st.session_state.agent.answer(question.strip())
                    st.session_state.chat_history.append(
                        {
                            "question": question.strip(),
                            "answer": result["answer"],
                            "sources": result.get("sources", []),
                        }
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"❌ Error generating answer: {exc}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — About
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("""
<div class="card">
<h3>🔬 How It Works — RAG Pipeline</h3>

```
Your Recipe Documents
        │
        ▼
  Document Loader  (PDF / TXT / DOCX)
        │
        ▼
  Text Splitter    (recursive character splitting)
        │
        ▼
  Embeddings       (sentence-transformers/all-MiniLM-L6-v2)
        │
        ▼
  FAISS Vector Store  ◄──── your question (embedded)
        │  top-k nearest chunks
        ▼
  IBM WatsonX LLM  (Granite / Llama / Mixtral)
        │
        ▼
  Grounded Answer  +  Source Citations
```
</div>

<div class="card">
<h3>📦 Technology Stack</h3>

| Layer | Technology |
|---|---|
| **UI** | Streamlit |
| **LLM** | IBM WatsonX AI (Granite 13B / Llama 3 / Mixtral) |
| **Embeddings** | sentence-transformers all-MiniLM-L6-v2 |
| **Vector Store** | FAISS (CPU) |
| **RAG Framework** | LangChain + langchain-ibm |
| **Document Parsing** | PyPDF2, pdfplumber, python-docx |
</div>

<div class="card">
<h3>💡 Tips for Best Results</h3>
<ul>
<li>Upload well-formatted recipe PDFs or text files for accurate retrieval.</li>
<li>Keep <b>Chunk Size</b> around 500–700 for recipe content.</li>
<li>Increase <b>Top-K</b> if answers feel incomplete.</li>
<li>Lower <b>Temperature</b> (≤ 0.3) for factual ingredient / step questions.</li>
<li>Raise <b>Temperature</b> (0.6–0.8) for creative recipe suggestions.</li>
</ul>
</div>
""", unsafe_allow_html=True)
