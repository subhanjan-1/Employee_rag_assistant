from langchain_core.documents import Document
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

from chains.prompts import RAG_PROMPT
from config import Settings
from tools.employee_tools import TOOLS


def format_context(documents: list[Document]) -> str:
    if not documents:
        return "No relevant context was retrieved."

    parts = []

    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "unknown")

        text = (
            f"[Source: {source}; chunk_id: {chunk_id}]\n"
            f"{doc.page_content}"
        )

        parts.append(text)

    return "\n\n".join(parts)


def extract_text(content) -> str:
    """Convert Gemini response content to a string."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if text:
                    text_parts.append(str(text))

            elif isinstance(block, str):
                text_parts.append(block)

        return "".join(text_parts)

    return str(content)


def create_rag_chain(settings: Settings, retriever):

    model = ChatGoogleGenerativeAI(
        model=settings.chat_model,
        temperature=0
    )

    # Allow the model to request tools
    model_with_tools = model.bind_tools(TOOLS)

    tool_map = {
        tool.name: tool
        for tool in TOOLS
    }

    def run(inputs: dict) -> str:
        question = inputs["question"]
        history = inputs.get("history", [])

        # Retrieve relevant knowledge
        documents = retriever.invoke(question)
        
        context = format_context(documents)
        

        prompt_value = RAG_PROMPT.invoke({
            "question": question,
            "history": history,
            "context": context
        })

        messages = prompt_value.to_messages()

        response = model_with_tools.invoke(messages)

        # Execute requested tools
        if response.tool_calls:
            messages.append(response)

            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_call_id = tool_call["id"]

                selected_tool = tool_map.get(tool_name)

                if selected_tool is None:
                    tool_result = f"Tool '{tool_name}' is not available."

                else:
                    try:
                        tool_result = selected_tool.invoke(tool_args)

                    except Exception as error:
                        tool_result = f"Tool execution failed: {error}"

                messages.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call_id
                    )
                )

            # Generate final response using tool outputs
            response = model_with_tools.invoke(messages)

        return extract_text(response.content)

    return RunnableLambda(run)