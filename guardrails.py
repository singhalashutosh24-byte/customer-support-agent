"""Step 4: the guardrail. Plain code, no LLM.
Input: real order facts + the LLM's recommendation. Output: reject / human / allow."""
from datetime import date
from typing import NamedTuple

NORMAL_DAYS = 30        # refunds within this many days are normal
NORMAL_LIMIT = 2000     # Rs; above this a human must approve
LATE_AUTO_LIMIT = 500   # Rs; late claims up to this can be auto-approved, once per customer


class Decision(NamedTuple):
    action: str   # "reject", "human" or "allow"
    reason: str


def check_refund(order, customer_id, recommendation, late_auto_used=False, today=None):
    today = today or date.today()

    # 1. Facts that make a refund impossible, whatever the LLM says
    if order is None or order["customer_id"] != customer_id:
        return Decision("reject", "Order not found for this customer.")
    if order["refunded"]:
        return Decision("reject", "Order was already refunded.")

    # 2. The LLM's recommendation
    if recommendation == "reject":
        return Decision("reject", "The request did not qualify.")
    if recommendation != "approve":
        return Decision("human", "The agent was unsure.")

    # 3. The LLM wants to approve: check the limits ourselves
    age = (today - date.fromisoformat(order["order_date"])).days
    amount = order["amount"]
    if age <= NORMAL_DAYS:
        if amount <= NORMAL_LIMIT:
            return Decision("allow", f"Within {NORMAL_DAYS} days and Rs {amount} is within the limit.")
        return Decision("human", f"Rs {amount} is above the Rs {NORMAL_LIMIT} auto-approval limit.")
    if amount <= LATE_AUTO_LIMIT and not late_auto_used:
        return Decision("allow", f"Late claim of Rs {amount} is within the Rs {LATE_AUTO_LIMIT} limit.")
    return Decision("human", f"Late claim of Rs {amount} needs human review.")


if __name__ == "__main__":
    from db import create_db, get_order
    db = create_db()
    cases = [  # (customer, order, LLM recommendation, late_auto_used, expected)
        ("riya", "A1", "approve", False, "allow"),   # normal refund
        ("riya", "A2", "approve", False, "reject"),  # someone else's order
        ("riya", "A3", "approve", False, "human"),   # late, Rs 800
        ("riya", "A4", "approve", False, "allow"),   # late, Rs 400
        ("riya", "A4", "approve", True,  "human"),   # late allowance already used
        ("riya", "A5", "approve", False, "reject"),  # already refunded
        ("riya", "A1", "reject",  False, "reject"),  # LLM says reject
        ("riya", "A1", "unsure",  False, "human"),   # LLM unsure
        ("riya", "Z9", "approve", False, "reject"),  # no such order
        ("aman", "A2", "approve", False, "human"),   # Rs 5000
    ]
    for cust, oid, rec, used, expected in cases:
        d = check_refund(get_order(db, oid), cust, rec, used)
        status = "OK  " if d.action == expected else "FAIL"
        print(status, cust, oid, rec, "->", d.action, "|", d.reason)