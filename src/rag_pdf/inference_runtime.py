"""Reuse retrieval model weights across the document, USEK and gazette sections."""

import streamlit as st

from rag_pdf.embeddings import LocalEmbeddingModel
from rag_pdf.reranking import LocalReranker


@st.cache_resource(show_spinner=False, max_entries=2)
def _embedder(name, device, batch_size, _local_files_only):
    # Download permission affects a cache miss only, not the identity of weights
    # already loaded. Streamlit excludes the underscored argument from its key.
    return LocalEmbeddingModel(name, device, batch_size, local_files_only=_local_files_only)


def shared_embedder(name, device, batch_size, *, local_files_only=False):
    if name in {"BAAI/bge-m3", "Qwen/Qwen3-Embedding-0.6B"}:
        batch_size = min(batch_size, 16)
    return _embedder(name, device, batch_size, _local_files_only=local_files_only)


@st.cache_resource(show_spinner=False, max_entries=2)
def shared_reranker(name, device):
    return LocalReranker(name, device=device, local_files_only=True)
