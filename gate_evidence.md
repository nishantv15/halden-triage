# LLM task gate

Complaint id 8544656. True desk: **Cards**. Model: gemini-flash-lite-latest.

## 1. Exact prompt sent (v1) and exact response
```
You route customer complaints for a lender to exactly one of eight desks.

Desks:
- Credit reporting: credit reports, credit scores, errors on a credit file, disputes with credit bureaus
- Debt collection: debt collectors, collection calls or letters, debts the customer says are not theirs
- Cards: credit cards and prepaid cards
- Bank and transfers: checking or savings accounts, money transfers, virtual currency, money services
- Mortgage: home loans
- Student loan: student loans
- Vehicle loan: car loans or leases
- Other lending: payday, title, personal or advance loans, debt or credit management

Reply with ONLY the desk name, exactly as written above, and nothing else.

Complaint:
Transactions where made from XX/XX/XXXX to XX/XX/XXXX that addded up to the amount of XXXX or more. I made a police report and faxed it to them and they aproved one of the transactions for XXXX but denied the rest of my dispute ive re opened the claims more them 7 times and still denied. And i need my money
```
Response (v1): `Bank and transfers`  (mapped to: Bank and transfers, wrong)

## 2. Critique
- The v1 prompt had no rule for choosing between Cards and Bank and transfers. This complaint talks about disputed transactions and claims but never says "card" or "bank account", so the model had to guess, and it guessed Bank.
- The v1 prompt asked for only the desk name. With no reason in the answer, I could not tell whether the model misread the complaint or just picked between two close desks.
- The desk definitions were too short. "Cards: credit cards and prepaid cards" says nothing about disputes, fraud claims or chargebacks, which is how many card complaints are written.
- About my fix (v2): I wrote rule 2 while looking at this one complaint, so fixing it proves very little. The reason it gave is also weak, because it argues "without naming a bank account" when the text has no card clue either. I did not run v2 on all 40 complaints, because that would mean tuning the prompt on my own test set.

## 3. Corrected prompt (v2) and the response it produced
```
You route customer complaints for a lender to exactly one of eight desks.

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
Transactions where made from XX/XX/XXXX to XX/XX/XXXX that addded up to the amount of XXXX or more. I made a police report and faxed it to them and they aproved one of the transactions for XXXX but denied the rest of my dispute ive re opened the claims more them 7 times and still denied. And i need my money
```
Response (v2):
```
DESK: Cards
REASON: The customer mentions "Transactions where made" and "denied the rest of my dispute ive re opened the claims", which point to disputed charges without naming a bank account while involving claim and dispute
```
Mapped to: **Cards** (correct)
