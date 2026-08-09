from langchain_ollama import OllamaEmbeddings

from langchain_chroma import Chroma

persistent_directory = "db/chroma_db"

print(persistent_directory)

# Load embeddings and vector store

embedding_model = OllamaEmbeddings(model="nomic-embed-text")

db = Chroma(
    collection_name="cuad_documents",
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"},
)

# search for relevant documents

query = "What is the effective date of the agreement?"

retriever = db.as_retriever(search_kwargs={"k": 5})


relevant_docs = retriever.invoke(query)

print(db._collection.count())

print(f"User Query: {query}")
# Display results
print("--- Context ---")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")
