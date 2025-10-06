from typing import TypedDict, List, Tuple
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_mistralai import ChatMistralAI

from ..config import CFG
from .prompts import SYSTEM_PROMPT
from .memory import load_messages, save_message, trim_history_to_budget

class GraphState(TypedDict):
    chat_id: str
    user_text: str
    answer: str

_llm = ChatMistralAI(
    api_key=CFG.MISTRAL_API_KEY,
    model=CFG.MODEL,
    temperature=0.3,
    max_tokens=CFG.MAX_OUTPUT_TOKENS,
    # response_format={"type": "json_object"},
)

async def answer_text(state: GraphState) -> GraphState:
    chat_id = state["chat_id"]
    question = state["user_text"]

    # история
    history = await load_messages(chat_id, limit=100)

    trimmed = trim_history_to_budget(
        system_prompt=SYSTEM_PROMPT,
        history=history,
        user_text=question,
        max_context_tokens=CFG.MODEL_CONTEXT_TOKENS,
        max_output_tokens=CFG.MAX_OUTPUT_TOKENS,
    )

    # список сообщений для модели
    msgs: list = [SystemMessage(content=SYSTEM_PROMPT)]
    for role, content in trimmed:
        if role == "user":
            msgs.append(HumanMessage(content=content))
        elif role == "assistant":
            msgs.append(AIMessage(content=content))

    msgs.append(HumanMessage(content=question))

    resp = await _llm.ainvoke(msgs)
    answer = resp.content

    # сохраняем текущие сообщения в историю
    await save_message(chat_id, "user", question)
    await save_message(chat_id, "assistant", answer)

    return {"chat_id": chat_id, "user_text": question, "answer": answer}

_builder = StateGraph(GraphState)
_builder.add_node("answer_text", answer_text)
_builder.add_edge(START, "answer_text")
_builder.add_edge("answer_text", END)

app = _builder.compile()


async def generate_answer_from_plaintext(chat_id: str, prompt_text: str) -> str:
    state = {"chat_id": chat_id, "user_text": prompt_text, "answer": ""}
    result = await app.ainvoke(state)
    return result["answer"]
