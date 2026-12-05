import argparse

from config import Settings

from ingestion.indexer import ingest

from memory.history import (
    clear_history
)

from services.chat_service import (
    ChatService
)


def build_parser():

    parser = argparse.ArgumentParser(
        description="KnowledgeHub RAG CLI"
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True
    )

    ingest_parser = sub.add_parser(
        "ingest",
        help="Add/update knowledge chunks"
    )

    ingest_parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate the index"
    )

    ingest_parser.add_argument(
        "--yes-really-delete-index",
        action="store_true",
        help="Required confirmation for rebuild"
    )

    chat_parser = sub.add_parser(
        "chat",
        help="Start interactive chat"
    )

    chat_parser.add_argument(
        "--conversation-id",
        default="default"
    )

    return parser


def main():

    args = build_parser().parse_args()

    settings = Settings.from_env()

    if args.command == "ingest":

        if (
            args.yes_really_delete_index
            and not args.rebuild
        ):

            raise SystemExit(
                "--yes-really-delete-index "
                "is valid only with --rebuild"
            )

        count = ingest(
            settings,
            rebuild=args.rebuild,
            confirmed=args.yes_really_delete_index
        )

        print(
            f"Indexed {count} chunks."
        )

        return

    service = ChatService(
        settings
    )

    session_id = args.conversation_id

    print(
        f"Conversation: {session_id}"
    )

    print(
        "Commands: /clear, /exit"
    )

    while True:

        question = input(
            "You: "
        ).strip()

        if question == "/exit":
            break

        if question == "/clear":

            clear_history(
                session_id
            )

            print(
                "History cleared."
            )

            continue

        if question:

            answer = service.ask(
                session_id,
                question
            )

            print(
                "Assistant:",
                answer
            )


if __name__ == "__main__":
    main()