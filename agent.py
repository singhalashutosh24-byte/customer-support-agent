"""Step 6: LLM + tools + guardrail + human approval (the graph pauses for a person)."""
from datetime import date

from langchain_core.messages import AIMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from db import create_db, get_order, late_auto_used, record_refund
from guardrails import NORMAL_DAYS, check_refund
from tools import make_tools

SYSTEM = """You are a customer support agent for an online store. You only handle refund requests.
For a refund request:
1. An order ID looks like A1, A2 or A3. If the customer's message contains one, use it.
   Only ask for the order ID if the message has none.
2. Call lookup_order and check_policy.
3. Judge the request using the policy, the order facts and the customer's complaint.
4. Call propose_refund with your recommendation (approve, reject or unsure) and a short reason.
   Use 'unsure' if you cannot judge. The system makes the final decision and replies to the customer.
Take age and refund status only from the lookup_order result. Never guess them.
Use tools for all order facts. Never promise a refund. If the customer asks about anything else,
politely say you can only help with refunds."""


class State(MessagesState):
    proposal: dict   # what the LLM proposed
    decision: dict   # what the guardrail decided


def last_proposal(messages):
    """Find the arguments of the most recent propose_refund call."""
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call["name"] == "propose_refund":
                    return call["args"]
    return None


def after_tools(state: State):
    """If propose_refund just ran, go to the guardrail. Otherwise back to the LLM."""
    for m in reversed(state["messages"]):
        if not isinstance(m, ToolMessage):
            break
        if m.name == "propose_refund":
            return "guardrail"
    return "agent"


def is_late(order):
    return (date.today() - date.fromisoformat(order["order_date"])).days > NORMAL_DAYS


def build_graph(llm, tools, db, customer_id):
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: State):
        reply = llm_with_tools.invoke([("system", SYSTEM)] + state["messages"])
        return {"messages": [reply]}

    def guardrail(state: State):
        """Decide only. No money moves here."""
        proposal = last_proposal(state["messages"])
        order = get_order(db, proposal["order_id"])          # real data, not the LLM's reading
        d = check_refund(order, customer_id, proposal["recommendation"],
                         late_auto_used(db, customer_id))
        return {"proposal": proposal,
                "decision": {"action": d.action, "reason": d.reason,
                             "order_id": proposal["order_id"],
                             "llm_reason": proposal["reason"]}}

    def route(state: State):
        return {"allow": "pay", "human": "review", "reject": "refuse"}[state["decision"]["action"]]

    def pay(state: State):
        order = get_order(db, state["proposal"]["order_id"])
        record_refund(db, order, "paid_auto", is_late(order), state["decision"]["reason"])
        text = f"Your refund of Rs {order['amount']} for order {order['id']} has been approved."
        return {"messages": [AIMessage(content=text)]}

    def refuse(state: State):
        text = f"Sorry, we can't refund this request. {state['decision']['reason']}"
        return {"messages": [AIMessage(content=text)]}

    def review(state: State):
        """Pause here until a human decides. Nothing before interrupt() may change data."""
        order = get_order(db, state["proposal"]["order_id"])
        answer = interrupt({                                  # graph stops; this goes to the reviewer
            "order": order,
            "complaint": state["proposal"]["complaint"],
            "llm_recommendation": state["proposal"]["recommendation"],
            "llm_reason": state["proposal"]["reason"],
            "why_review": state["decision"]["reason"],
        })
        if answer.get("approved"):                            # runs after the reviewer answers
            record_refund(db, order, "paid_human", is_late(order), "Approved by human reviewer.")
            text = f"Our team approved your refund of Rs {order['amount']} for order {order['id']}."
        else:
            record_refund(db, order, "rejected", is_late(order), "Rejected by human reviewer.")
            text = "Our team reviewed your request and could not approve the refund."
        return {"messages": [AIMessage(content=text)]}

    graph = StateGraph(State)
    for name, fn in [("agent", agent), ("tools", ToolNode(tools)), ("guardrail", guardrail),
                     ("pay", pay), ("refuse", refuse), ("review", review)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)             # tool call -> "tools", else end
    graph.add_conditional_edges("tools", after_tools, ["guardrail", "agent"])
    graph.add_conditional_edges("guardrail", route, ["pay", "review", "refuse"])
    for name in ("pay", "refuse", "review"):
        graph.add_edge(name, END)
    return graph.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    db = create_db()
    customer_id = input("Log in as (riya/aman): ").strip().lower()
    tools, _ = make_tools(db, customer_id)
    app = build_graph(ChatOllama(model="qwen3:8b", temperature=0), tools, db, customer_id)
    config = {"configurable": {"thread_id": f"{customer_id}-session-1"}}
    while True:
        text = input("You: ").strip()
        if text.lower() in ("exit", "quit"):
            break
        if not text:
            continue
        result = app.invoke({"messages": [("user", text)]}, config)
        while result.get("__interrupt__"):                        # the graph is paused for a human
            case = result["__interrupt__"][0].value
            print("\n[REVIEWER] Case needs a decision:")
            for key, value in case.items():
                print(f"   {key}: {value}")
            approved = input("[REVIEWER] Approve this refund? (y/n): ").strip().lower() == "y"
            result = app.invoke(Command(resume={"approved": approved}), config)
        print("Agent:", result["messages"][-1].content)
        print("[decision]", result.get("decision"))