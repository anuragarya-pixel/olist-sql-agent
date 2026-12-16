"""The agent itself, built as a LangGraph state machine.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> check -> END
                  \\--(final answer)-------------------------/

* agent: the LLM reads the conversation, plans, and either calls tools or answers.
* tools: runs run_sql / search_reviews / calculator and returns the results.
* check: output guardrail that flags figures not backed by any tool result.
"""

from pathlib import Path
from typing import Annotated, Iterator, Optional, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent import config
from agent.guardrails import UNVERIFIED_NOTE, unsupported_answer
from agent.prompts import build_system_prompt, get_schema
from agent.tools import make_tools

STEP_LIMIT_NOTE = "You have used the maximum number of tool calls. Answer now with the results you have."


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int  # how many rounds of tool calls have been made for this question


def get_llm(api_key: str, model: str = config.DEFAULT_MODEL) -> BaseChatModel:
    from langchain_groq import ChatGroq

    return ChatGroq(api_key=api_key, model=model, temperature=0, max_retries=3)


def _current_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Messages after the user's latest question."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1 :]
    return messages


def build_agent(llm: BaseChatModel, db_path: Path = config.DB_PATH, max_steps: int = config.MAX_AGENT_STEPS):
    tools = make_tools(db_path)
    llm_with_tools = llm.bind_tools(tools)
    system = SystemMessage(build_system_prompt(get_schema(db_path)))

    def agent_node(state: AgentState):
        steps = state.get("steps", 0)
        if steps >= max_steps:  # guardrail: stop endless tool loops
            reply = llm.invoke([system, *state["messages"], HumanMessage(STEP_LIMIT_NOTE)])
            return {"messages": [AIMessage(content=reply.content)]}
        reply = llm_with_tools.invoke([system, *state["messages"]])
        return {"messages": [reply], "steps": steps + (1 if reply.tool_calls else 0)}

    def route(state: AgentState) -> str:
        return "tools" if state["messages"][-1].tool_calls else "check"

    def check_node(state: AgentState):
        last = state["messages"][-1]
        answer = last.content if isinstance(last.content, str) else str(last.content)
        if not answer.strip():
            answer = "Sorry, I couldn't produce an answer. Please rephrase the question."
        outputs = [m.content for m in _current_turn(state["messages"]) if isinstance(m, ToolMessage)]
        if unsupported_answer(answer, outputs):
            answer += UNVERIFIED_NOTE
        if answer == last.content:
            return {}
        return {"messages": [AIMessage(content=answer, id=last.id)]}  # same id = replace

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("check", check_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "check": "check"})
    graph.add_edge("tools", "agent")
    graph.add_edge("check", END)
    return graph.compile()


def stream_agent(agent, question: str, history: Optional[list[AnyMessage]] = None) -> Iterator[dict]:
    """Run the agent and yield readable events as they happen:

    {"type": "tool_call",   "name": ..., "args": {...}}
    {"type": "tool_result", "name": ..., "content": str, "artifact": dict | None}
    {"type": "answer",      "content": str}
    """
    state = {"messages": [*(history or []), HumanMessage(question)], "steps": 0}
    answer = ""
    for update in agent.stream(state, stream_mode="updates", config={"recursion_limit": 50}):
        for node, data in update.items():
            for msg in (data or {}).get("messages", []):
                if node == "agent" and getattr(msg, "tool_calls", None):
                    for call in msg.tool_calls:
                        yield {"type": "tool_call", "name": call["name"], "args": call["args"]}
                elif node == "tools":
                    yield {"type": "tool_result", "name": msg.name, "content": msg.content,
                           "artifact": getattr(msg, "artifact", None)}
                elif isinstance(msg, AIMessage):
                    answer = msg.content
    yield {"type": "answer", "content": answer}


def run_agent(agent, question: str, history: Optional[list[AnyMessage]] = None) -> dict:
    """Run to completion. Returns the answer, every step, and the last successful SQL result."""
    steps, answer, last_sql = [], "", None
    for event in stream_agent(agent, question, history):
        if event["type"] == "answer":
            answer = event["content"]
        else:
            steps.append(event)
            art = event.get("artifact")
            if event["type"] == "tool_result" and event["name"] == "run_sql" and art and "rows" in art:
                last_sql = art
    return {"answer": answer, "steps": steps, "last_sql": last_sql}
