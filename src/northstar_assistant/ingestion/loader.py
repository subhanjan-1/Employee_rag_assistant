from pathlib import Path
from langchain_core.documents import Document


def load_knowledge_base(
    directory: str | Path
) -> list[Document]:

    root = Path(directory).resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Knowledge directory does not exist: {root}"
        )

    documents = []

    for path in sorted(root.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {".md", ".txt"}:
            continue

        text = path.read_text(
            encoding="utf-8"
        )

        if not text.strip():
            continue

        relative_source = (
            path
            .relative_to(root)
            .as_posix()
        )

        document = Document(
            page_content=text,

            metadata={
                "source": relative_source,
                "file_name": path.name,
                "file_type": path.suffix.lower().lstrip(".")
            }
        )

        documents.append(document)

    return documents