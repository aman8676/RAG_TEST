import os

from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader,
    PyPDFLoader
)

from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# ============================================================
# 1. LOAD DOCUMENTS
# ============================================================

def load_documents(dataset_path):

    print("\n--- Loading documents ---")

    # Check whether dataset folder exists
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"The directory {dataset_path} does not exist."
        )

    # --------------------------------------------------------
    # Load TXT files
    # --------------------------------------------------------

    txt_loader = DirectoryLoader(
        path=dataset_path,
        glob="full_contract_txt/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={
            "encoding": "utf-8"
        }
    )

    txt_documents = txt_loader.load()

    print(f"TXT documents loaded: {len(txt_documents)}")


    # --------------------------------------------------------
    # Load PDF files
    # --------------------------------------------------------

    pdf_loader = DirectoryLoader(
        path=dataset_path,
        glob="full_contract_pdf/**/*.pdf",
        loader_cls=PyPDFLoader,
        use_multithreading=True,
        max_concurrency=8
    )

    pdf_documents = pdf_loader.load()

    print(f"PDF pages loaded: {len(pdf_documents)}")


    # --------------------------------------------------------
    # Add metadata to TXT documents
    # --------------------------------------------------------

    for doc in txt_documents:

        source_path = doc.metadata.get("source", "")

        doc.metadata.update({
            "file_type": "txt",
            "dataset": "CUAD",
            "filename": os.path.basename(source_path)
        })


    # --------------------------------------------------------
    # Add metadata to PDF documents
    # --------------------------------------------------------

    for doc in pdf_documents:

        source_path = doc.metadata.get("source", "")

        doc.metadata.update({
            "file_type": "pdf",
            "dataset": "CUAD",
            "filename": os.path.basename(source_path)
        })


    # Combine TXT + PDF
    documents = txt_documents + pdf_documents

    print(f"\nTotal documents/pages loaded: {len(documents)}")

    return documents


# ============================================================
# 2. SPLIT DOCUMENTS INTO CHUNKS
# ============================================================

def split_documents(
    documents,
    chunk_size=1000,
    chunk_overlap=0
):

    print("\n--- Splitting documents into chunks ---")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    print(f"\nTotal chunks created: {len(chunks)}")


    # --------------------------------------------------------
    # Show first 5 chunks
    # --------------------------------------------------------

    if chunks:

        for i, chunk in enumerate(chunks[:5]):

            print(f"\n--- Chunk {i + 1} ---")

            print(
                f"Source: "
                f"{chunk.metadata.get('source', 'Unknown')}"
            )

            print(
                f"Length: "
                f"{len(chunk.page_content)} characters"
            )

            print("Contents:")

            print(chunk.page_content)

            print("-" * 50)


        if len(chunks) > 5:

            print(
                f"\n... and "
                f"{len(chunks) - 5} more chunks"
            )


    return chunks


# ============================================================
# 3. CREATE VECTOR STORE
# ============================================================

def create_vector_store(
    chunks,
    persist_directory="db/chroma_db",
    batch_size=50
):

    print("\n--- Creating vector store ---")


    # --------------------------------------------------------
    # Create Ollama embedding model
    # --------------------------------------------------------

    print("Loading nomic-embed-text embedding model...")

    embedding_model = OllamaEmbeddings(
        model="nomic-embed-text"
    )


    # --------------------------------------------------------
    # Create ChromaDB
    # --------------------------------------------------------

    vectorstore = Chroma(
        collection_name="cuad_documents",

        embedding_function=embedding_model,

        persist_directory=persist_directory,

        collection_metadata={
            "hnsw:space": "cosine"
        }
    )


    total_chunks = len(chunks)

    print(f"Total chunks to embed: {total_chunks}")


    # --------------------------------------------------------
    # Process chunks in batches
    # --------------------------------------------------------


    already_embedded = vectorstore._collection.count()
    
    start_index = already_embedded

    for i in range(start_index, total_chunks, batch_size):

        

        batch = chunks[i:i + batch_size]

        start = i + 1

        end = min(
            i + batch_size,
            total_chunks
        )

        print(
            f"\nEmbedding chunks "
            f"{start} to {end} "
            f"of {total_chunks}"
        )


        vectorstore.add_documents(batch)


    print("\n--- Finished creating vector store ---")

    print(
        f"Vector store created and saved to: "
        f"{persist_directory}"
    )

    return vectorstore


# ============================================================
# 4. MAIN FUNCTION
# ============================================================

def main():

    print("\n==============================")
    print("Starting RAG Ingestion Pipeline")
    print("==============================")


    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    dataset_path = "RAG Testing/CUAD_v1"

    persistent_directory = "db/chroma_db"


    print(persistent_directory)



    # --------------------------------------------------------
    # Check whether DB already exists
    # --------------------------------------------------------

    if os.path.exists(persistent_directory):

        print(
            "\nVector store already exists."
        )

        print(
            "No need to re-process documents."
        )

        return


    # ========================================================
    # STEP 1: LOAD DOCUMENTS
    # ========================================================

    documents = load_documents(
        dataset_path
    )


    # ========================================================
    # STEP 2: CHUNK DOCUMENTS
    # ========================================================

    chunks = split_documents(
        documents,
        chunk_size=1000,
        chunk_overlap=0
    )


    # Safety check
    if not chunks:

        print("No chunks were created.")

        return


    # ========================================================
    # STEP 3: CREATE EMBEDDINGS + VECTOR DATABASE
    # ========================================================

    vectorstore = create_vector_store(
        chunks,
        persist_directory=persistent_directory,
        batch_size=50
    )


    print("\n==============================")
    print("Ingestion Complete!")
    print("==============================")

    print(
        "\nYour CUAD documents are now "
        "stored in ChromaDB and ready for RAG."
    )


    return vectorstore


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":



    main()