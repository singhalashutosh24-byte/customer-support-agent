"""Step 3: the agent graph (LLM + tools).
There is no guardrail yet, so nothing is ever paid out."""
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from db import create_db
from tools import make_tools

SYSTEM = """You are a customer support agent for an online store. You only handle refund requests.
For a refund request:
1. An order ID looks like A1, A2 or A3. If the customer's message contains one, use it.
   Only ask for the order ID if the message has none.
2. Call lookup_order and check_policy.
3. Judge the request using the policy and the order facts.
4. Call propose_refund with your recommendation (approve, reject or unsure) and a short reason.
Never say a refund has been issued. After propose_refund, tell the customer their request
has been reviewed and the final decision will come from the system.
Use tools for all order facts. If the customer asks about anything else, politely say you can only help with refunds."""


def build_graph(llm, tools):
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: MessagesState):
        reply = llm_with_tools.invoke([("system", SYSTEM)] + state["messages"])
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # tool call -> "tools", otherwise end
    graph.add_edge("tools", "agent")                       # tool result goes back to the LLM
    return graph.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    db = create_db()
    tools, proposals = make_tools(db, "riya")  # pretend Riya is logged in
    app = build_graph(ChatOllama(model="qwen2.5:7b", temperature=0), tools)
    config = {"configurable": {"thread_id": "riya-session-1"}}
    while True:
        text = input("You: ").strip()
        if text.lower() in ("exit", "quit"):
            break
        result = app.invoke({"messages": [("user", text)]}, config)
        print("Agent:", result["messages"][-1].content)
        print("[proposals so far]", proposals)