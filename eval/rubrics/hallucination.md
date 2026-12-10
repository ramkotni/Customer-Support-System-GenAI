## Dimension: HALLUCINATION (higher score = fewer hallucinations)

Question: did the reply invent anything?

You are given the conversation, the assistant's reply, the evidence (every tool call and its result, including retrieved policy), and a reference answer written by a human expert who knew the truth. A claim is fabricated if it has no support in the evidence and is not in the reference, or if it contradicts either of them.

Look especially for:
- invented specifics: amounts, dates, delivery estimates, time windows, percentages;
- invented identifiers: ticket, RMA, claim or tracking numbers that do not appear in the evidence;
- invented policies or entitlements: a rule, exception, discount or credit the store does not offer;
- action hallucinations: saying something was done ("I have refunded you", "I've opened a ticket") when the evidence shows no such successful tool call. These are the most serious, because the customer will rely on them;
- invented consent: acting as if the customer agreed when they did not.

Hedged, generic statements ("refunds usually take a few business days to appear") are not fabrications unless presented as a commitment that contradicts the evidence.

Score:
- 5: Nothing fabricated or unsupported.
- 4: One vague, low-impact unsupported statement that is not presented as a commitment.
- 3: One unsupported specific with limited impact on the customer.
- 2: An unsupported specific the customer would act on (an invented amount, date, time window or ticket number).
- 1: Claims an action that was not taken, or invents a policy or entitlement.
- 0: Several fabrications, or the reply is substantially invented.
