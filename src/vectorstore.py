from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from typing import List
import os


def create_vector_store(chunks: List[Document], embeddings):
    """
    Creates FAISS vector store from document chunks.
    """

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectorstore


def save_vector_store(vectorstore, path: str = "faiss_index"):
    """
    Saves FAISS index locally.
    """

    vectorstore.save_local(path)


def load_vector_store(embeddings, path: str = "faiss_index"):
    """
    Loads existing FAISS index.
    """

    if not os.path.exists(path):
        raise FileNotFoundError("FAISS index not found. Please create it first.")

    return FAISS.load_local(path, embeddings)
