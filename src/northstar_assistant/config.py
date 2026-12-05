from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


def get_positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))

    if value <= 0:
        raise ValueError(f"{name} must be greater than 0")

    return value


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    chat_model: str
    embedding_model: str
    vector_backend: str
    collection_name: str
    knowledge_dir: Path
    chroma_dir: Path
    database_url: str | None
    chunk_size: int
    chunk_overlap: int
    retrieval_k: int

    @classmethod
    def from_env(cls) -> "Settings":
        vector_backend = os.getenv(
            "VECTOR_BACKEND",
            "chroma"
        ).lower()

        if vector_backend not in {"chroma", "pgvector"}:
            raise ValueError(
                "VECTOR_BACKEND must be 'chroma' or 'pgvector'"
            )

        google_api_key = (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

        if not google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY or GEMINI_API_KEY is missing from .env"
            )

        os.environ["GOOGLE_API_KEY"] = google_api_key

        chunk_size = get_positive_int(
            "CHUNK_SIZE",
            800
        )

        chunk_overlap = int(
            os.getenv("CHUNK_OVERLAP", "120")
        )

        if chunk_overlap < 0:
            raise ValueError(
                "CHUNK_OVERLAP cannot be negative"
            )

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"
            )

        database_url = os.getenv("DATABASE_URL")

        if vector_backend == "pgvector" and not database_url:
            raise ValueError(
                "DATABASE_URL is required when VECTOR_BACKEND=pgvector"
            )

        return cls(
            google_api_key=google_api_key,
            chat_model=os.getenv(
                "CHAT_MODEL",
                "gemini-2.5-flash"
            ),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                "models/gemini-embedding-001"
            ),
            vector_backend=vector_backend,
            collection_name=os.getenv(
                "COLLECTION_NAME",
                "knowledgehub"
            ),
            knowledge_dir=Path(
                os.getenv(
                    "KNOWLEDGE_DIR",
                    "knowledge"
                )
            ),
            chroma_dir=Path(
                os.getenv(
                    "CHROMA_DIR",
                    ".chroma"
                )
            ),
            database_url=database_url,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            retrieval_k=get_positive_int(
                "RETRIEVAL_K",
                4
            )
        )