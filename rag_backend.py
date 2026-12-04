"""
rag_backend.py
RAG backend for the Recipe Q&A Agent — compatible with LangChain 0.2+ / 1.x.
Uses the modern LCEL (LangChain Expression Language) pipeline instead of the
deprecated RetrievalQA chain that was removed in LangChain 1.x.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# ── Document loaders ───────────────────────────────────────────────────────
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)

# ── Text splitter ──────────────────────────────────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Embeddings (local CPU, no extra API needed) ────────────────────────────
from langchain_community.embeddings import HuggingFaceEmbeddings

# ── Vector store ───────────────────────────────────────────────────────────
from langchain_community.vectorstores import FAISS

# ── IBM WatsonX LLM ────────────────────────────────────────────────────────
from langchain_ibm import WatsonxLLM

# ── LCEL primitives ────────────────────────────────────────────────────────
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableMap


# ══════════════════════════════════════════════════════════════════════════════
# Prompt template
# ══════════════════════════════════════════════════════════════════════════════
RECIPE_PROMPT_TEMPLATE = """You are a helpful culinary assistant with expertise in recipes and cooking techniques.
Use ONLY the context below — which comes from recipe documents — to answer the user's question accurately.
If the answer is not in the context, say "I couldn't find that information in the provided recipe documents."

Context:
{context}

Question: {question}

Helpful Answer:"""


def _format_docs(docs) -> str:
    """Concatenate retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


# ══════════════════════════════════════════════════════════════════════════════
# RecipeRAGAgent
# ══════════════════════════════════════════════════════════════════════════════
class RecipeRAGAgent:
    """
    End-to-end RAG agent that:
    1. Loads documents (PDF / TXT / DOCX)
    2. Splits them into chunks
    3. Embeds chunks with sentence-transformers
    4. Stores embeddings in a FAISS index
    5. At query time, retrieves top-k chunks and feeds them to WatsonX LLM
       via a modern LCEL chain (no deprecated RetrievalQA).
    """

    def __init__(
        self,
        api_key: str,
        project_id: str,
        endpoint: str = "https://us-south.ml.cloud.ibm.com",
        model_id: str = "ibm/granite-13b-chat-v2",
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
        top_k_docs: int = 4,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.api_key = api_key
        self.project_id = project_id
        self.endpoint = endpoint
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k_docs = top_k_docs
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # ── Embeddings ─────────────────────────────────────────────────────
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # ── WatsonX LLM ────────────────────────────────────────────────────
        self.llm = WatsonxLLM(
            model_id=self.model_id,
            url=self.endpoint,
            apikey=self.api_key,
            project_id=self.project_id,
            params={
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
                "stop_sequences": ["\n\nHuman:", "\n\nQuestion:"],
            },
        )

        self.vectorstore: FAISS | None = None
        self._chain = None                 # built after first ingest
        self._last_source_docs: list = []  # stashed for citation

    # ── Document ingestion ─────────────────────────────────────────────────
    def _load_single_file(self, path: str) -> list:
        ext = Path(path).suffix.lower()
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(path)
            elif ext in (".doc", ".docx"):
                loader = Docx2txtLoader(path)
            else:
                loader = TextLoader(path, encoding="utf-8")
            return loader.load()
        except Exception as exc:
            print(f"[WARN] Could not load {path}: {exc}")
            return []

    def ingest_documents(self, file_paths: list[str]) -> int:
        """
        Load, split, embed and index the given files.
        Returns the total number of text chunks indexed.
        """
        all_docs = []
        for fp in file_paths:
            docs = self._load_single_file(fp)
            for doc in docs:
                doc.metadata["source"] = Path(fp).name
            all_docs.extend(docs)

        if not all_docs:
            raise ValueError("No content could be extracted from the uploaded files.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )
        chunks = splitter.split_documents(all_docs)

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        self._build_chain()
        return len(chunks)

    # ── LCEL chain ────────────────────────────────────────────────────────
    def _build_chain(self) -> None:
        """Build a modern LCEL RAG chain (replaces deprecated RetrievalQA)."""
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k_docs},
        )
        prompt = PromptTemplate(
            template=RECIPE_PROMPT_TEMPLATE,
            input_variables=["context", "question"],
        )

        # Stash source docs as a side-effect so answer() can return them
        agent_self = self

        def retrieve_and_stash(question: str):
            docs = retriever.invoke(question)
            agent_self._last_source_docs = docs
            return _format_docs(docs)

        self._chain = (
            RunnableMap({
                "context": lambda q: retrieve_and_stash(q),
                "question": RunnablePassthrough(),
            })
            | prompt
            | self.llm
            | StrOutputParser()
        )

    # ── Public query interface ─────────────────────────────────────────────
    def answer(self, question: str) -> dict[str, Any]:
        """
        Run the RAG pipeline and return:
            {"answer": str, "sources": list[str]}
        """
        if self._chain is None:
            raise RuntimeError(
                "Knowledge base not initialised. Call ingest_documents() first."
            )

        answer_text: str = self._chain.invoke(question).strip()

        sources: list[str] = []
        seen: set[str] = set()
        for doc in self._last_source_docs:
            src = doc.metadata.get("source", "unknown")
            if src not in seen:
                seen.add(src)
                sources.append(src)

        return {"answer": answer_text, "sources": sources}
