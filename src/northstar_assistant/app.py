from functools import lru_cache
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import Settings
from services.chat_service import ChatService
from memory.history import clear_history
from evaluation.evaluator import NorthstarEvaluator
from retrieval.retriever import create_retriever
from chains.rag_chain import create_rag_chain


# App setup
app = FastAPI(
    title="Northstar Employee Knowledge Assistant",
    version="1.0.0"
)

settings = Settings.from_env()
chat_service = ChatService(settings)


# Request / Response models
class ChatRequest(BaseModel):
    thread_id: str
    message: str


class ChatResponse(BaseModel):
    thread_id: str
    answer: str


class EvaluationResponse(BaseModel):
    dataset_size: int
    top_k: int
    summary: dict
    results: list[dict]


# Home
@app.get("/", tags=["Health"])
def home():
    return {
        "message": "Northstar Employee Knowledge Assistant API"
    }


# Create conversation
@app.post("/session", tags=["Chat"])
def create_session():
    return {
        "thread_id": str(uuid4())
    }


# Chat
@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"]
)
def chat(request: ChatRequest):

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    answer = chat_service.ask(
        conversation_id=request.thread_id,
        question=request.message
    )

    return ChatResponse(
        thread_id=request.thread_id,
        answer=answer
    )


# Delete conversation
@app.delete(
    "/session/{thread_id}",
    tags=["Chat"]
)
def delete_session(thread_id: str):

    clear_history(thread_id)

    return {
        "message": "Conversation cleared",
        "thread_id": thread_id
    }


# Create evaluator only once
@lru_cache(maxsize=1)
def get_evaluator() -> NorthstarEvaluator:

    retriever = create_retriever(settings)

    rag_chain = create_rag_chain(
        settings,
        retriever
    )

    return NorthstarEvaluator(
        retriever=retriever,
        rag_chain=rag_chain,
        top_k=5
    )


# RAG evaluation
@app.post(
    "/evaluate",
    response_model=EvaluationResponse,
    tags=["Evaluation"],
    summary="Evaluate Northstar RAG"
)
def evaluate():

    try:
        evaluator = get_evaluator()
        return evaluator.run()

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed: {error}"
        ) from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8080,
        reload=True
    )