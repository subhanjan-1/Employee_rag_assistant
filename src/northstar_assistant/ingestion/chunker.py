import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _chunk_id(
    source: str,
    content: str,
    position: int
) -> str:

    text = (
        f"{source}\n"
        f"{position}\n"
        f"{content}"
    )

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def split_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True
    )

    chunks = splitter.split_documents(
        documents
    )

    for position, chunk in enumerate(chunks):

        source = str(
            chunk.metadata.get(
                "source",
                "unknown"
            )
        )

        start = int(
            chunk.metadata.get(
                "start_index",
                position
            )
        )

        chunk.metadata["chunk_id"] = _chunk_id(
            source,
            chunk.page_content,
            start
        )

        chunk.metadata["chunk_index"] = position

    return chunks