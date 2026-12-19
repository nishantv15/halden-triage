"""C5 gate: first prompt and response for one misrouted complaint, then a corrected prompt on it (1 call)."""
import pandas as pd
import c3_llm_router as c3   # reuses keys, model choice and helpers

CID = 8544656  # true desk: Cards, v1 router said: Bank and transfers
ev = pd.read_csv("eval40.csv").set_index("complaint_id")
ans = pd.read_csv("llm_answers.csv").set_index("complaint_id")
text = str(ev.loc[CID, "narrative"])[: c3.MAX_CHARS]

v1_prompt = c3.PROMPT.format(complaint=text)
v1_resp = ans.loc[CID, "raw_answer"]

PROMPT_V2 = """You route customer complaints for a lender to exactly one of eight desks.

Desks:
- Credit reporting: credit reports, credit scores, errors on a credit file, disputes with credit bureaus
- Debt collection: debt collectors, collection calls or letters, debts the customer says are not theirs
- Cards: credit cards and prepaid cards, including disputed charges, fraud claims and chargebacks on a card
- Bank and transfers: checking or savings accounts, money transfers, virtual currency, money services, including unauthorised debits from a bank account
- Mortgage: home loans
- Student loan: student loans
- Vehicle loan: car loans or leases
- Other lending: payday, title, personal or advance loans, debt or credit management

Rules:
1. Route by the product the money moved through, not by the customer's mood or by words like "money" or "dispute" alone.
2. If the complaint is about disputed transactions or charges and refers to "claims", "disputes" or "transactions" without naming a bank account, check for card clues (card, charge, merchant, chargeback). If card clues exist, choose Cards.
3. If two desks still fit, choose the one the customer's main request is about.

Reply in exactly this format and nothing else:
DESK: <desk name exactly as written above>
REASON: <one sentence quoting the words in the complaint that decided it>

Complaint:
{complaint}"""

v2_prompt = PROMPT_V2.format(complaint=text)
v2_resp = c3.ask(v2_prompt)
desk_line = next((l for l in v2_resp.splitlines() if l.upper().startswith("DESK:")), v2_resp)
v2_desk = c3.to_desk(desk_line.split(":", 1)[-1])

md = f"""# LLM task gate

Complaint id {CID}. True desk: **{ev.loc[CID, 'desk']}**. Model: {c3.MODEL}.

## 1. Exact prompt sent (v1) and exact response
```
{v1_prompt}
```
Response (v1): `{v1_resp}`  (mapped to: {ans.loc[CID, 'pred_desk']}, wrong)

## 2. Critique
- (see gate_evidence.md)

## 3. Corrected prompt (v2) and the response it produced
```
{v2_prompt}
```
Response (v2):
```
{v2_resp}
```
Mapped to: **{v2_desk}** ({'correct' if v2_desk == ev.loc[CID, 'desk'] else 'still wrong, reported honestly'})
"""
open("gate_evidence.md", "w").write(md)
open("prompt_v2.txt", "w").write(PROMPT_V2)
print(md)
print("Total calls this run, including the model list:", c3.calls)
