import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(name="test")

collection.add(
    ids=["1"],
    documents=["Hello world"],
    metadatas=[{"source": "test"}]
)

print(collection.query(query_texts=["hello"], n_results=1))