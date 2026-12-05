from threading import Lock
from langchain_core.chat_history import InMemoryChatMessageHistory


_histories = {}
_lock = Lock()


def get_history(conversation_id: str) -> InMemoryChatMessageHistory:

    if not conversation_id.strip():
        raise ValueError("conversation_id cannot be empty")

    with _lock:

        if conversation_id not in _histories:
            _histories[conversation_id] = InMemoryChatMessageHistory()

        return _histories[conversation_id]


def append_turn(
    conversation_id: str,
    user_message: str,
    ai_message: str
):

    history = get_history(conversation_id)

    history.add_user_message(user_message)
    history.add_ai_message(ai_message)


def clear_history(conversation_id: str):

    with _lock:
        history = _histories.pop(conversation_id, None)

    if history:
        history.clear()