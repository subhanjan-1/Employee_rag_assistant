from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings
)

from config import Settings


def create_embeddings(
    settings: Settings
):

    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model
    )


def create_vector_store(
    settings: Settings
):

    embeddings = create_embeddings(
        settings
    )

    if settings.vector_backend == "chroma":

        from langchain_chroma import Chroma

        return Chroma(
            collection_name=settings.collection_name,
            embedding_function=embeddings,
            persist_directory=str(
                settings.chroma_dir
            )
        )

    from langchain_postgres import PGVector

    return PGVector(
        embeddings=embeddings,
        collection_name=settings.collection_name,
        connection=settings.database_url,
        use_jsonb=True
    )


def delete_index(
    settings: Settings
):

    store = create_vector_store(
        settings
    )

    store.delete_collection()