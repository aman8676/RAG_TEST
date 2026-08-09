from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

# ----------------------------------------
# Persistent Chroma Database
# ----------------------------------------

persistent_directory = "db/chroma_db"

# ----------------------------------------
# Load Embedding Model
# ----------------------------------------

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)

# ----------------------------------------
# Load Existing Chroma Database
# ----------------------------------------

db = Chroma(
    collection_name="cuad_documents",
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"},
)

# ----------------------------------------
# User Query
# ----------------------------------------

query = "What is the effective date of the agreement?"

# ----------------------------------------
# Create Retriever
# ----------------------------------------

retriever = db.as_retriever(
    search_kwargs={"k": 5}
)

# Optional:
# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 5,
#         "score_threshold": 0.3
#     }
# )

# ----------------------------------------
# Retrieve Relevant Documents
# ----------------------------------------

relevant_docs = retriever.invoke(query)

print(f"Total Documents : {db._collection.count()}")

print(f"\nUser Query: {query}")

print("\n--- Retrieved Context ---\n")

for i, doc in enumerate(relevant_docs, start=1):
    print(f"Document {i}")
    print(doc.page_content)
    print()

# ----------------------------------------
# Build Prompt
# ----------------------------------------

combined_input = f"""
Based on the following documents, answer the user's question.

Question:
{query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}

Instructions:
- Answer ONLY using the retrieved documents.
- Do not make up information.
- If the answer is not found, say:
"I don't have enough information to answer that question based on the provided documents."
"""

# ----------------------------------------
# Load Ollama LLM
# ----------------------------------------
model = ChatOllama(
    model="hermes3:3b",
    temperature=0
)

# ----------------------------------------
# Messages
# ----------------------------------------

messages = [
    SystemMessage(
        content="You are a helpful assistant."
    ),
    HumanMessage(
        content=combined_input
    ),
]

# ----------------------------------------
# Generate Response
# ----------------------------------------

result = model.invoke(messages)

print("\n--- Generated Response ---")

print("ans is ___\n")
print(result.content)