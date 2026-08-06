from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

embedding = OllamaEmbeddings(model="nomic-embed-text")

db = Chroma(
    collection_name="cuad_documents",
    embedding_function=embedding,
    persist_directory="db/chroma_db"
)
print("hello")
print(db._collection.count())
