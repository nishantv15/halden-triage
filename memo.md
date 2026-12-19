# Halden Credit: which router should triage complaints?

## Situation
Halden gets free-text complaints and a coordinator sends each one to one of eight desks. If it lands at the wrong desk, it waits in a re-route queue and the customer's response clock keeps running. I wanted to know two things: can a router do this job, and is a trained classical model or a prompted LLM the better choice? The data is 20,000 real, public CFPB complaints. I did not test attacks on the router.

## What I built
- A TF-IDF plus logistic regression router, trained on 16,000 complaints (seed 42, split by desk) and logged in MLflow.
- A Gemini router (`gemini-flash-lite-latest`, temperature 0, one call per complaint) that answers with a desk name.
- Both scored on my own eval-40 (5 complaints per desk). The classical router was also scored on 4,000 held-out complaints.

## Results
| Router | Accuracy | Macro-F1 | Misroutes per 1,000 |
|---|---|---|---|
| TF-IDF + logistic regression (eval-40) | 0.700 | 0.691 | 300 |
| LLM, prompted (eval-40) | 0.800 | 0.796 | 200 |

Classical router on the held-out split: accuracy 0.858, macro-F1 0.715.

A router that always picks Credit reporting already scores 0.604, so 0.858 is a gain of about 25 points, not a near-perfect score. Accuracy also hides the small desks. The classical router found only 10 of 59 Other lending complaints and 32 of 75 Vehicle loan complaints, which is why macro-F1 is just 0.715.

For the re-route queue: on eval-40 the classical router misroutes 300 per 1,000 and the LLM 200. But on the held-out split the classical router misroutes only 142 per 1,000. Eval-40 has 5 complaints per desk, so the small desks it handles badly weigh as much as Credit reporting, which is 60% of real traffic and where it does well. So the real queue would look closer to 142 per 1,000, about 140 re-routes if 1,000 complaints came in a week. The LLM is ahead by 4 complaints out of 40, which is too small a gap to call it the winner.

## What I would deploy
The classical router, for now. It is scored on 4,000 complaints, it is cheap and fast, and it needs no outside service. The LLM did better on my small test, but that was only 40 complaints, it runs on a free model name that can change, and I have not tried manipulated complaints on it. If a balanced test of about 200 labelled complaints shows the LLM ahead by more than 5 points of macro-F1, I would switch, or send only the classical router's unsure cases to the LLM. When the router fails, the customer whose complaint reaches the wrong desk waits longer. These are mostly Other lending, Vehicle loan and Debt collection customers.

## Risks
The classical router pushes small desks into Credit reporting. Other lending recall is 0.169, Vehicle loan is 0.427, and 153 of 438 Debt collection complaints went to Credit reporting. The LLM got 8 of 40 wrong, mostly Cards versus Bank and "this account is not mine" complaints that it sent to Credit reporting. Some of those labels are debatable, since the CFPB product labels are noisy. The LLM also depends on a free provider. I did not test attacks or guardrails, so an LLM router could be tricked by a complaint written to manipulate it. My prompt fix in the gate was made for one complaint only.

## What I would monitor
Every week I would check the desk mix and complaint length against the training data, how many complaints humans re-route from each desk, and how many go to Credit reporting. I would also hand-label about 40 fresh complaints and re-score the router. If an LLM is used, I would watch the share of unparseable answers and whether the model name has changed.
