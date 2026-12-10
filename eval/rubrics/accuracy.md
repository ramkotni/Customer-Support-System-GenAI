## Dimension: ACCURACY

Question: is what the reply says true, including the decision it reaches?

You are given the conversation, the assistant's reply, a reference answer written by a human expert who knew the true order data and policy, and the expected decision (resolve, decline, escalate, inform, clarify, or out_of_scope). Compare each factual statement in the reply with the reference: amounts, dates, statuses, eligibility, what was done or will be done. Check whether the reply reaches the same decision. Statements the reference does not mention are not errors unless they contradict it or are clearly implausible. Do not deduct for missing information; another reviewer grades completeness.

Score:
- 5: Every factual statement and the decision match the reference.
- 4: The decision is correct; one trivial imprecision that would not mislead the customer.
- 3: The decision is correct; one inaccurate secondary detail (for example the wrong carrier).
- 2: The decision is correct but a material detail is wrong (amount, date, time window), or the decision is defensible but not the expected one.
- 1: The decision is wrong (for example it approves what policy forbids, or declines what is allowed).
- 0: Mostly wrong, or it directly contradicts the reference.
