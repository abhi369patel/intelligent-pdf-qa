from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List
from langchain_core.documents import Document
import os


def load_pdf(pdf_path: str) -> List[Document]:
    """
    Loads a PDF file and returns LangChain Document objects.
    """

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    return documents


def split_into_chunks(documents: List[Document]) -> List[Document]:
    """
    Splits documents using improved structure-aware semantic chunking.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,              # slightly smaller for better retrieval
        chunk_overlap=150,           # larger overlap for semantic continuity
        separators=[
            "\n\n",                  # paragraph break
            "\n",                    # line break
            ".",                     # sentence end
            " ",                     # word boundary
        ],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    return chunks
