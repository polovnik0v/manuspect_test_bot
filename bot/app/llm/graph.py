from __future__ import annotations
from typing import TypedDict, List

import re
import httpx
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage

from ..config import CFG
from .prompts import SYSTEM_PROMPT
from .memory import load_messages, save_message, trim_history_to_budget



async def http_get(url: str, timeout: float = 12.0) -> str:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as cli:
        r = await cli.get(url)
        r.raise_for_status()
        return r.text


# ручка Manuspect
async def get_manuspect_element(element_id: int = 1) -> str:
    url = f"https://manuspect.ru/api/client/v1/element/{element_id}"
    try:
        return await http_get(url)
    except Exception as e:
        return f"Ошибка запроса к Manuspect: {type(e).__name__}: {e}"


class GraphState(TypedDict):
    chat_id: str
    user_text: str
    messages: List[BaseMessage]
    answer: str


def _make_openai_client() -> OpenAI:
    base = "http://185.68.244.75:4000/v1"  

    http_client = httpx.Client(
        http2=False,                       
        timeout=httpx.Timeout(5.0, read=25.0, connect=5.0),
        headers={"Connection": "close"},   
        trust_env=False                    
    )

    return OpenAI(
        api_key=CFG.OPENAI_API_KEY,
        base_url=base,
        http_client=http_client,
    )


_client = _make_openai_client()


TOOLING_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\n\n"
    "Если пользователь пишет «за работу» — верни содержимое открытой ручки "
    "Manuspect /element/1 без изменений.\n"
    "Если пользователь пишет «за работу <число>», используй это число как element_id.\n"
    "Для остальных сообщений отвечай как обычно, учитывая контекст."
)

async def maybe_handle_trigger(state: GraphState) -> GraphState:
    """
    если в сообщении есть «за работу [id]», то дергаем ручку
    """
    text = (state["messages"][-1].content if state["messages"] else state["user_text"]).strip().lower()
    m = re.fullmatch(r"за\s+работу(?:\s+(\d+))?", text)
    if not m:
        return state

    element_id = int(m.group(1)) if m.group(1) else 1
    result = await get_manuspect_element(element_id)
    new_msgs = state["messages"] + [AIMessage(content=result)]
    return {**state, "messages": new_msgs, "answer": result}


def _lc_to_openai_messages(msgs: List[BaseMessage]) -> list[dict]:
    out: list[dict] = []
    if not msgs or not isinstance(msgs[0], SystemMessage):
        out.append({"role": "system", "content": TOOLING_SYSTEM_PROMPT})

    for m in msgs:
        if isinstance(m, SystemMessage):
            out.append({"role": "system", "content": m.content})
        elif isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            if m.content and str(m.content).strip():
                out.append({"role": "assistant", "content": m.content})
        else:
            continue

    if out and out[-1]["role"] != "user":
        out.append({"role": "user", "content": "Продолжай."})
    return out


def call_model(state: GraphState) -> GraphState:
    """
    вызов openai
    """
    msgs = state["messages"]
    oai_messages = _lc_to_openai_messages(msgs)

    try:
        resp = _client.chat.completions.create(
            model=CFG.MODEL,                  # например, "gpt-4o-mini" или алиас на LiteLLM
            messages=oai_messages,
            temperature=0.3,
            max_tokens=CFG.MAX_OUTPUT_TOKENS,
            stream=False,                     # важно: чтобы SDK не добавлял stream_options
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            text = "Не смог ответить"
    except Exception as e:
        text = f"LLM недоступна: {type(e).__name__}: {e}"

    new_msgs = msgs + [AIMessage(content=text)]
    return {**state, "messages": new_msgs, "answer": text}


# сборка графа
_builder = StateGraph(GraphState)
_builder.add_node("maybe_trigger", maybe_handle_trigger)
_builder.add_node("call_model", call_model)

_builder.add_edge(START, "maybe_trigger")
_builder.add_conditional_edges(
    "maybe_trigger",
    lambda s: "__end__" if (s.get("answer") or "") else "call_model",
    {"__end__": END, "call_model": "call_model"},
)
_builder.add_edge("call_model", END)

app = _builder.compile()


# текст -> ответ
async def generate_answer_from_plaintext(chat_id: str, prompt_text: str) -> str:
    question = (prompt_text or "").strip()
    #история
    history = await load_messages(chat_id, limit=100)

    trimmed = trim_history_to_budget(
        system_prompt=SYSTEM_PROMPT,
        history=history,
        user_text=question,
        max_context_tokens=CFG.MODEL_CONTEXT_TOKENS,
        max_output_tokens=CFG.MAX_OUTPUT_TOKENS,
    )

    # сообщения
    msgs: List[BaseMessage] = []
    for role, content in trimmed:
        content = (content or "").strip()
        if not content:
            continue
        if role == "user":
            msgs.append(HumanMessage(content=content))
        elif role == "assistant":
            msgs.append(AIMessage(content=content))

    msgs.append(HumanMessage(content=question))

    # прогон графа
    result = await app.ainvoke({"chat_id": chat_id, "user_text": question, "messages": msgs, "answer": ""})
    final_answer = result.get("answer") or ""

    await save_message(chat_id, "user", question)
    await save_message(chat_id, "assistant", final_answer)

    return final_answer
