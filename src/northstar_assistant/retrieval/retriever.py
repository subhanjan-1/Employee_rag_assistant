from config import Settings
from vectorstore.factory import (
    create_vector_store
)


def create_retriever(
    settings: Settings
):

    vector_store = create_vector_store(
        settings
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",

        search_kwargs={
            "k": settings.retrieval_k
        }
    )

    return retriever