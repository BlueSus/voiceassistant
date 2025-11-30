import chromadb
from uuid import uuid4

# NEW API — no Settings(), no chroma_db_impl
client = chromadb.PersistentClient(path="J:/BlueBus/vecdb")

# Create (or get) a collection
collection = client.get_or_create_collection(
    name="bluebus_memory",
    metadata={"hnsw:space": "cosine"}  # cosine similarity
)


def add_vector_memory(text: str):
    """Store a text memory into the vector database."""
    doc_id = str(uuid4())
    collection.add(
        ids=[doc_id],
        documents=[text]
    )
    return doc_id


def retrieve_memories(query: str, n=5):
    """Retrieve the most relevant memories to a query."""
    results = collection.query(
        query_texts=[query],
        n_results=n
    )

    docs = results.get("documents", [[]])
    return docs[0] if docs else []
