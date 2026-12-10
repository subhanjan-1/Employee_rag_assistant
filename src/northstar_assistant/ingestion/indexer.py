from config import Settings

from ingestion.loader import (
    load_knowledge_base
)

from ingestion.chunker import (
    split_documents
)

from vectorstore.factory import (
    create_vector_store,
    delete_index
)


def ingest(
    settings: Settings,
    rebuild: bool = False,
    confirmed: bool = False
) -> int:

    if rebuild:

        if not confirmed:
            raise PermissionError(
                "Rebuild deletes the existing index. "
                "Explicit confirmation is required."
            )

        delete_index(settings)

    documents = load_knowledge_base(
        settings.knowledge_dir
    )

    chunks = split_documents(
        documents,
        settings.chunk_size,
        settings.chunk_overlap
    )

    if not chunks:
        return 0

    vector_store = create_vector_store(
        settings
    )

    ids = [
        str(chunk.metadata["chunk_id"])
        for chunk in chunks
    ]

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    return len(chunks)
if __name__ == "__main__":
    settings = Settings.from_env()

    print("Starting knowledge base ingestion...")

    count = ingest(settings)

    print(f"Successfully indexed {count} chunks.")
    print(f"Knowledge directory: {settings.knowledge_dir}")
    print(f"Vector backend: {settings.vector_backend}")
    print(f"Collection: {settings.collection_name}")
