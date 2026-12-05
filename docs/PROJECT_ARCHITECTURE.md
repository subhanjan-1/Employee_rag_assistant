# Architecture guide

```text
CLI / optional API
       |
 Chat service ---- Conversation-scoped history
       |
    RAG chain
       |---------------- Prompt template + chat model
       |
    Retriever
       |
 Chroma OR pgvector
       ^
 Ingestion: load -> split -> metadata/stable IDs -> embeddings -> index
```

## Module boundaries
- `config.py`: environment-backed settings and validation.
- `ingestion/loader.py`: discover/load source files.
- `ingestion/chunker.py`: split and attach stable metadata.
- `ingestion/indexer.py`: orchestrate safe ingestion/upsert.
- `vectorstore/factory.py`: selected backend construction.
- `retrieval/retriever.py`: backend-independent retriever creation.
- `chains/prompts.py`: prompt templates and system instructions.
- `chains/rag_chain.py`: LCEL composition, context formatting and answer generation.
- `memory/history.py`: isolated per-conversation history.
- `services/chat_service.py`: coordinates history and RAG execution.
- `cli.py`: user interface.

Use stable chunk IDs, retain source metadata, keep prompts/config out of orchestration code, and do not share one global history across sessions. Document any rebuild operation and require explicit intent before deleting an index.
