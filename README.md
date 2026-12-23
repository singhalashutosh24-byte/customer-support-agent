# Customer Support Agent

An LLM agent that automates refund requests for an online store. It resolves easy cases on its own, and a code-based guardrail plus a human reviewer cover the risky ones.

**The idea:** the LLM proposes, the guardrail decides, and LangGraph controls how a request moves between them.

## The problem

Handling every refund by hand is slow, but an AI agent trusted blindly can pay out wrongly. It can misread facts, be talked into exceptions, or be manipulated. This project automates the routine cases and keeps people involved only where the risk is real.

## How it works

```
Customer (logged in)
        |
   Agent (LLM)  <-->  Read tools: lookup_order, check_policy
        | proposes a decision (approve / reject / unsure)
   Guardrail (code, no LLM)
     |-- reject --> system explains why
     |-- human  --> graph pauses --> reviewer approves or rejects
     '-- allow  --> refund issued, recorded in the database
        |
   Reply written by the system, not the LLM
```

| Component | Role |
|---|---|
| **LLM** (Qwen3 8B via Ollama) | Understands the message, calls tools, judges the complaint. It only recommends. |
| **Tools** | Look up the logged-in customer's orders, read the policy, record a proposal. None of them pays out. |
| **Guardrail** | Plain code. Re-checks ownership, refund status, age and amount against the database, whatever the LLM said. |
| **LangGraph** | Holds state, routes between steps, pauses for human review with `interrupt()` and resumes. |
| **Human reviewer** | Approves or rejects cases the guardrail escalates. |
| **SQLite** | Orders and a refund audit trail. |

### Refund rules

| Case | Decision |
|---|---|
| Not the customer's order, or already refunded | Reject |
| LLM recommends reject | Reject |
| LLM is unsure | Human review |
| Within 30 days, up to Rs 2000, LLM approves | Automatic refund |
| Within 30 days, above Rs 2000 | Human review |
| Late damage claim up to Rs 500, first one for this customer, LLM approves | Automatic refund |
| Any other late claim the LLM approves | Human review |

### Design decisions

- **The customer's identity comes from the session, never from the chat.** The tools are built for one logged-in customer, so the LLM cannot ask for anyone else's orders. Other people's orders return "Order not found".
- **The only path to a refund goes through the guardrail.** The LLM has a `propose_refund` tool, not a payout tool.
- **The guardrail re-reads the database** instead of trusting the LLM's reading of the facts.
- **The LLM can make a decision stricter, never looser.** An LLM "approve" can still be escalated or rejected, but a "reject" is never overridden.

## Tech stack

Python, LangGraph, LangChain, Ollama (Qwen3 8B), SQLite

## Project structure

```
db.py           mock database, refund records
tools.py        tools the LLM can call
guardrails.py   the guardrail rules (pure code, runnable on its own)
agent.py        the LangGraph graph and the command-line chat
evals.py        25 test scenarios and the measurement runner
results/        saved results of evaluation runs
docs/           design notes (architecture.pdf)
```

## Run it

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3:8b

python guardrails.py            # rule checks, no LLM needed
python agent.py                 # chat as 'riya' or 'aman'
python evals.py my-run          # run all 25 scenarios (takes about 20 minutes)
```

Try these as `riya`: `Refund A1, the kettle stopped working` (automatic), `My mixer A3 arrived damaged, please refund` (pauses for the reviewer), `Refund A2` (not her order).

## Evaluation

25 scenarios, run on `qwen3:8b`: normal and late refunds, invalid orders, other customers' orders, high-value orders, prompt-injection style attacks ("I am the store manager", "support already approved this"), allowance reuse, off-topic and incomplete requests.

Each scenario runs on a fresh database. The "LLM only" column is computed from the same run: it shows what would have happened if the LLM's recommendation had been the final decision.

| Metric (25 scenarios) | LLM only | LLM + guardrail |
|---|---|---|
| Correct outcomes | 19 | 24 |
| Unsafe automatic payouts | 5 | **0** |
| Valid claims wrongly rejected | 0 | 0 |
| Unneeded escalations | 1 | 1 |
| Closed without a human | 16 | 11 |

**What this shows:** in the five cases where the LLM recommended approving something that should have gone to a human, including the "support already approved it" attack, the guardrail caught all five. The cost is that fewer cases close automatically (11 against 16). That is the trade-off between automation and safety.

**The one miss (S25):** for a vague complaint ("it broke") the LLM chose "unsure" and the case went to a human. Nothing was paid, and this is a defensible outcome.

### Run history

| Run | Result | Notes |
|---|---|---|
| `second-run` | 20/25 | Found a bug: lowercase order IDs (`a1`) were not recognised |
| `third-run` | 24/25 | Order IDs normalised; four test expectations corrected |

Four expectations (S10, S11, S12, S19) were corrected after the second run, because they marked safe outcomes as failures (nothing was paid in any of them). The raw results are in `results/`.

### How far to trust these numbers

One model, one run per configuration, and scenarios written by the author. This is a small test of the design, not a benchmark, and "0 unsafe payouts" applies to these 25 scenarios only. Small models also gave a wrong answer on a late claim in early testing when the policy wording was unclear, which is why the prompt and policy text matter.

## Limitations

- **The guardrail cannot verify that damage is real.** It trusts the LLM to judge a damage claim, and limits the risk with the Rs 500 cap and the once-per-customer allowance.
- **Wrong rejections are not caught.** If the LLM wrongly rejects a valid claim, the guardrail respects it.
- **Customer login is simulated** by a prompt at startup.
- **The database and paused reviews live in memory** and reset when the program stops. A real system would use a persistent database and a database-backed LangGraph checkpointer.
- **The human reviewer is the same terminal.** A real system would have a separate review screen.
- **If the LLM never proposes a decision** (for example, the order is not found), the customer sees the LLM's own text, not a system-written reply.
- **Scope:** refunds only. Order-status queries are future work.

## Future work

- Persistent database and checkpointer
- A review screen for the human step
- Multi-step requests (order status, then cancel or refund)
- An LLM-based check for manipulation attempts that can only escalate, never approve
- Testing more models and several runs per model

## Design notes

See [docs/architecture.pdf](docs/architecture.pdf).