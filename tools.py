"""Step 2: the tools the LLM can call."""
from datetime import date
from typing import Literal

from langchain_core.tools import tool

from db import get_order

POLICY = (
    "Refunds are allowed within 30 days of the order. "
    "After 30 days, a claim that the item arrived damaged is still eligible for review. "
    "Recommend approve if the damage claim is believable, unsure if unclear, "
    "and reject if there is no damage claim. "
    "Orders refunded once cannot be refunded again."
)


def make_tools(db, customer_id):
    """Build tools for ONE logged-in customer.

    customer_id comes from the login session. It is captured here and is
    not a tool argument, so the LLM can never choose whose orders to see.
    """
    proposals = []  # propose_refund records here; the graph reads it in Step 3

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up one of the customer's orders by ID: item, amount in Rs, age in days, refund status."""
        order = get_order(db, order_id)
        if not order or order["customer_id"] != customer_id:
            return "Order not found."  # same reply for missing and other people's orders
        age = (date.today() - date.fromisoformat(order["order_date"])).days
        return (f"item={order['item']}, amount=Rs {order['amount']}, "
                f"age={age} days, already_refunded={bool(order['refunded'])}")

    @tool
    def check_policy() -> str:
        """Get the store's refund policy."""
        return POLICY

    @tool
    def propose_refund(
        order_id: str,
        complaint: str,
        recommendation: Literal["approve", "reject", "unsure"],
        reason: str,
    ) -> str:
        """Propose a decision on a refund request. This does NOT pay anything.
        Use 'unsure' if the complaint is unclear or you cannot judge it."""
        proposals.append({"order_id": order_id, "complaint": complaint,
                          "recommendation": recommendation, "reason": reason})
        return "Proposal recorded. A final decision will be made by the system."

    return [lookup_order, check_policy, propose_refund], proposals


if __name__ == "__main__":
    from db import create_db
    db = create_db()
    tools, proposals = make_tools(db, "riya")
    lookup, policy, propose = tools
    for oid in ["A1", "A3", "A2", "A5", "Z9"]:
        print(oid, "->", lookup.invoke({"order_id": oid}))
    print(policy.invoke({}))
    print(propose.invoke({"order_id": "A3", "complaint": "arrived damaged",
                          "recommendation": "approve", "reason": "plausible"}))
    print(proposals)
