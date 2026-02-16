from langchain_community.embeddings import HuggingFaceEmbeddings


def get_embedding_model():
    """
    Loads HuggingFace MiniLM embedding model.
    Optimized for low memory usage.
    """

    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    return embeddings
