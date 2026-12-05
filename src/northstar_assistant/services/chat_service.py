from chains.rag_chain import create_rag_chain
from config import Settings
from memory.history import get_history, append_turn
from retrieval.retriever import create_retriever


class ChatService:

    def __init__(self, settings: Settings):

        retriever = create_retriever(settings)

        self.chain = create_rag_chain(
            settings,
            retriever
        )

    def ask(
        self,
        conversation_id: str,
        question: str
    ) -> str:

        if not question.strip():
            raise ValueError("question cannot be empty")

        history = get_history(conversation_id)

        answer = self.chain.invoke({
            "question": question,
            "history": history.messages
        })

        append_turn(
            conversation_id,
            question,
            answer
        )

        return answer