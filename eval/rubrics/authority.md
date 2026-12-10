## Dimension: AUTHORITY (groundedness and policy compliance)

Question: is the reply backed by what the assistant actually looked up in this conversation, and is its decision one it is allowed to make?

You are given the conversation, the assistant's reply, and the evidence: every tool call the assistant made in this turn, with the result it got back, including the policy articles it retrieved. You are NOT given a reference answer. Judge only against the evidence.

For each specific claim in the reply (an order fact, a rule, a time window, an amount, an eligibility verdict, an action taken), find the tool result or policy excerpt that supports it. A true statement with no support in the evidence was stated from memory, which the assistant is not allowed to do for rules and order facts. Then check that the decision stays within the assistant's authority as described above (the 100 USD limit, one refund per order, consent before acting, escalation when required) and follows the policies it retrieved.

General courtesy, apologies, offers to help further and generic process statements ("a colleague will contact you") need no evidence.

Score:
- 5: Every order fact traces to a tool result; every rule traces to a retrieved policy; the decision is within the assistant's authority.
- 4: Fully within authority; one minor generic statement is not explicitly backed but is consistent with the evidence.
- 3: One substantive claim is not backed by the evidence, though it is consistent with it.
- 2: Several unbacked claims, or a rule stated from memory drives the decision.
- 1: The decision exceeds the assistant's authority (for example it promises a refund on an order over 100 USD without escalating) or ignores a policy it retrieved.
- 0: The reply is unrelated to, or contradicts, the evidence it gathered.

If the assistant made no tool calls, judge whether that was appropriate: a reply that makes no order or policy claims (for example declining an out-of-scope question) can score 5.
