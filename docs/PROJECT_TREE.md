# Project tree

```text
northstar_employee_knowledge_assistant/
├── README.md
├── requirements.txt OR environment.yml
├── pyproject.toml / .env.example / .gitignore
├── data/knowledge_base/       # 9 synthetic Markdown source documents
├── docs/                      # architecture, deliverables, later-phase plan
├── src/northstar_assistant/
│   ├── config.py / cli.py
│   ├── ingestion/              # loader, chunker, indexer
│   ├── vectorstore/            # Chroma or pgvector factory
│   ├── retrieval/              # retriever construction
│   ├── chains/                 # prompts and RAG chain
│   ├── memory/                 # conversation-scoped history
│   └── services/               # application orchestration
└── tests/
```

Starter source modules intentionally contain TODOs rather than a completed solution.
