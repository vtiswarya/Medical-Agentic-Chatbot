
from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI

from app.config import settings


# Initialize API clients only once
@lru_cache(maxsize=1)
def clients():

    if not settings.OPENAI_API_KEY or not settings.PINECONE_API_KEY:
        raise ValueError(
            "OpenAI and Pinecone API keys must be set."
        )

    return (
        OpenAI(api_key=settings.OPENAI_API_KEY),
        Pinecone(api_key=settings.PINECONE_API_KEY)
    )


# Create or connect to Pinecone index
def ensure_index():

    _, pc = clients()

    if not pc.has_index(settings.PINECONE_INDEX):

        pc.create_index(
            name=settings.PINECONE_INDEX,
            dimension=1024,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

    return pc.Index(settings.PINECONE_INDEX)


# Generate embeddings
def embed(texts):

    ai, _ = clients()

    response = ai.embeddings.create(
        model=settings.OPENAI_EMBEDDING_MODEL,
        input=texts,
        dimensions=1024
    )

    return [
        item.embedding
        for item in response.data
    ]


# Search medical knowledge
def search_kb(query, top_k=5):

    index = ensure_index()

    vector = embed([query])[0]

    result = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True
    )

    matches = []

    for item in result.matches:

        metadata = item.metadata or {}

        matches.append({
            "page": metadata.get("page", "Unknown"),
            "text": metadata.get("text", ""),
            "score": round(float(item.score or 0), 3),
            "source": metadata.get("source", "Gale")
        })

    return matches
