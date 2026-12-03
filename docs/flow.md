# Request Flow: Browser → Backend → Agent → Model → Browser

How one customer question travels through the system, and why the pieces are
arranged this way.

For *why* the agent is designed as it is, see `agent-harness-draft.md`. This
document is only the path a request takes.

---

## 1. The whole picture

```
  BROWSER  (frontend/, React)
     │  POST /api/v1/conversations/{id}/messages/stream   {"content": "..."}
     │  ◀── text/event-stream: start · delta × N · meta · done
     ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  BACKEND  (app/)                                                         │
│                                                                          │
│  routers/conversations.py   ownership check, then StreamingResponse       │
│          │                                                               │
│  services/chat_stream.py    persists the turn, emits SSE frames           │
│          │                                                               │
│          │  respond(question, history, customer_id)                      │
│          ▼                                                               │
│  ╔══════════════════════════════════════════════════════════════════╗    │
│  ║  AGENT  (app/agent/)                                             ║    │
│  ║                                                                  ║    │
│  ║  responder.py    assembles model + tools + loop per request       ║    │
│  ║        │                                                          ║    │
│  ║  harness/loop.py   reason → act → observe, max 10 times           ║    │
│  ║        │                           │                              ║    │
│  ║        ▼                           ▼                              ║    │
│  ║   MODEL GATEWAY              13 TOOLS                             ║    │
│  ║   models.py                  tools/                               ║    │
│  ╚════════│═════════════════════════│══════════════════════════════╝    │
│           │                         │                                   │
│           │                    ┌────┴─────────────────┐                 │
│           │                    │ 12 tools: HTTP       │ 1 tool:         │
│           │                    │ back into THIS API ──┼─┐  in-process   │
│           │                    └──────────────────────┘ │  vector search│
│           │                                             │               │
│  ◀────────┼─────────────────────────────────────────────┘               │
│  (the agent is an ordinary client of its own backend — see §5)          │
└───────────│──────────────────────────────────────────────────────────────┘
            ▼
   Anthropic / OpenAI                           var/chroma  +  _KB/
```

---

## 2. The seam: the backend does not know the agent exists

The backend depends on one method, not on the agent:

```python
# app/services/chat_responder.py
async def respond(
    *, question: str,                # the new question
    history: list[ContextMessage],   # prior COMPLETE turns, oldest first
    customer_id: int,                # who is asking
) -> AsyncIterator[ResponseChunk]:
    ...  # yield ResponseChunk(text=…) repeatedly, then one ResponseChunk(meta=…)
```

`get_chat_responder()` in `app/api/deps.py` chooses the implementation per
request:

| Provider key configured | Responder |
|---|---|
| no | `StubChatResponder` — canned answers, so the app runs offline |
| yes | `AgentResponder` — the real harness |

This is the **only** point where the two halves touch. It is why the agent could
be swapped in without changing a line of the frontend, the routers, or the
database layer.

---

## 3. Step by step

### Step 1 — the request lands

`POST /conversations/{id}/messages/stream` → `stream_message` in
`app/api/v1/routers/conversations.py`.

Ownership is verified **before** any streaming begins, so an unauthorised
request gets a normal JSON error (403) rather than a half-open event stream.
The handler then returns a `StreamingResponse` wrapping `stream_turn`.

### Step 2 — the turn is persisted before the answer exists

`stream_turn` in `app/services/chat_stream.py`:

1. creates a `pending` turn,
2. stores the customer's question,
3. **pre-allocates the answer's message ID**,
4. builds `history` from prior *completed* turns,
5. emits the `start` frame carrying all those IDs.

The IDs exist before generation starts, which is what lets the client reconcile
its optimistic UI with real server state immediately.

> **Why this function opens its own database session.** FastAPI closes a
> request's `yield` dependencies — the DB session included — *before* a
> `StreamingResponse` body is consumed. Using the request session inside the
> generator would fail at runtime. So `stream_turn` opens sessions from the
> shared sessionmaker itself.

### Step 3 — handoff

`stream_turn` calls `responder.respond(...)`. From this point the backend is a
pipe:

| Yielded by the agent | Sent to the browser |
|---|---|
| `ResponseChunk(text=…)` | `event: delta` |
| `ResponseChunk(meta=…)` | `event: meta` |
| (generator finishes) | `event: done` |
| exception | `event: error` |

### Step 4 — the agent assembles itself, per request

`AgentResponder.respond` in `app/agent/responder.py`:

| Action | Why per-request |
|---|---|
| `models.resolve(model_id)` | validates the model, yields its context window for budgets |
| `Scratchpad(...)` | short-term memory for this one question |
| `ToolAPIClient(customer_id)` | **scoped to the asking customer** |
| `build_tools(client)` | 13 tools closed over that client |
| `AgentLoop(...)` | wired with model, tools, compactor, budget |

Tools are built per request precisely so the customer scope can be baked into
them (§5).

### Step 5 — the loop

`AgentLoop.run` in `app/agent/harness/loop.py`:

```
    system prompt + compacted history + the question
                      │
                      ▼
            model.ainvoke(messages)
                      │
          ┌───────────┴───────────┐
       no tool calls          tool calls
          │                       │
          ▼                       ▼
   this turn IS the answer   run tools concurrently
   → split into chunks       → append observations
   → emit → exit             → compact if over budget
                             → iterate (max 10)
```

Four ways out:

| Exit | Behaviour |
|---|---|
| no tool calls | normal — stream that message |
| iteration 10 | stop, emit a plain "I couldn't resolve this" message |
| harness error | short apology; internal detail never leaks |
| `CancelledError` | re-raised — the customer pressed Stop |

### Step 6 — the answer comes back

Only the **final** model turn is emitted as text. It is split into word-sized
chunks so the UI animates, then one `meta` chunk carries the tools used, the
`_KB` citations and the escalation flag — which the UI renders as the chips
under the reply.

### Step 7 — close out

- `chat_stream` writes the answer and marks the turn `complete`
- the responder's `finally` closes the HTTP client and appends the run to
  `logs/decision-log.md`

The turn is persisted whatever happens: on cancellation or failure the partial
text is kept and the turn is marked `error`, so the UI can offer Retry.

---

## 4. Where the inputs come from

| Input | Source | Note |
|---|---|---|
| `question` | the request body | |
| `history` | `ConversationService.build_history()` | **completed** turns only — a failed exchange never becomes context |
| `customer_id` | the authenticated `X-Customer-Id` | never from the model |
| `model_id` | *not yet wired* | every run uses `LLM_MODEL`; see decision D1 |
| system prompt | `app/agent/prompts/system.md` | ~860 tokens, on every call |
| policy | `_KB/` via `var/chroma` | retrieved, never memorised |

---

## 5. The part that surprises people: the agent calls its own backend

The 12 order/customer/ticket tools do **not** import the service layer or touch
the database. They issue **HTTP requests to the same FastAPI application**, at
`AGENT_API_BASE_URL`, carrying:

```
X-API-Key:     <the agent's service key>
X-Customer-Id: <the customer who asked>
```

So the request re-enters the backend through the front door and passes every
check the API applies to anyone: authentication, customer-ownership, policy
gates, rate limits.

**Why this is worth the round trip.** "Could the agent leak another customer's
order?" has a structural answer rather than a hopeful one:

- `customer_id` is baked into the client at construction;
- **no tool exposes `customer_id` as a parameter**, so the model has no way to
  express a request for someone else's data;
- even if it somehow did, the API answers `403 ownership_violation`.

The business rules are enforced in one place — the API — not duplicated in
prompt text that a model may ignore. The API refuses a second refund on an
order whatever the model believes.

**The cost.** The agent depends on a server it runs inside. If that server
restarts or its event loop stalls, the agent's own tools return
`api_unreachable`. Running `uvicorn --reload` while testing means any file save
can break an in-flight turn this way.

**The exception.** `search_policy` runs in-process, not over HTTP: lexical
scoring fused with the local Chroma index, with the blocking embedding call
pushed to a thread so it cannot stall the event loop.

---

## 6. A real trace

From `logs/decision-log.md` — *"tell me order status for order id is 1"*:

```
Run · claude-sonnet-5-5 · customer 1 · answered · 2 iterations · 6249 ms

| # | Action      | Arguments        | Observation                          | Result |
| 1 | `get_order` | {"order_id": 1}  | delivery_estimate, order, tracking   | ok     |

Policies cited: none
Escalated: no
Exit: model returned no tool calls
```

Iteration 1 called one tool; iteration 2 returned prose with no tool calls, so
that was the answer. One tool call answered a question that would have taken
three separate endpoint calls — that is the read-aggregation design paying off.

The same log also shows the failure path, when the server was restarting:

```
| 1 | `find_customer_orders` | {}  | api_unreachable … | **error** |
| 1 | `get_order`            | …   | api_unreachable … | **error** |
| 2 | `create_ticket`        | …   | api_unreachable … | **error** |
```

The agent refused to invent a status, told the customer, and tried to escalate —
which also failed, because the ticket API was equally unreachable. Correct
behaviour under failure, visible after the fact because every step is logged.

---

## 7. Reading the code in order

1. `app/api/v1/routers/conversations.py` — `stream_message`
2. `app/services/chat_stream.py` — `stream_turn`
3. `app/api/deps.py` — `get_chat_responder`
4. `app/agent/responder.py` — `AgentResponder.respond`
5. `app/agent/harness/loop.py` — `AgentLoop.run`
6. `app/agent/tools/client.py` — `ToolAPIClient`
7. `app/agent/tools/policy.py` — `search_policy`
