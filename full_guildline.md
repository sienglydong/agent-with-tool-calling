Practice 09 — Full LangGraph Agent Pipeline

This demo combines the main Session 1 + Session 2 ideas into one graph:

User
  ↓
LangGraph State
  ↓
Agent Node (LLM decides)
  ↓
Tool call?
  ├── No → END
  │
  └── Yes
       ↓
   Harness / Control Layer
       ├── Allowlist
       ├── Schema/type validation
       ├── Business validation
       ├── Tool-call budget
       ├── Failure boundary
       └── Human approval for sensitive actions
                    ↓
                 Tool
                    ↓
                DB / API
                    ↓
              ToolMessage
                    ↓
               Agent Node
                    ↺

Run

From your existing project directory:

python 09_full_pipeline_langgraph.py

The file reuses the existing tools.py functions:

search_products()
check_stock()
get_product()
reserve_product()

Demo 1 — normal agent loop

Enter:

Find the cheapest laptop that is currently in stock.

Explain the loop as:

User gives a goal.

Agent node asks the LLM what to do next.

LLM requests search_products_tool.

Harness validates it.

Tool runs against PostgreSQL.

Result becomes a ToolMessage.

Graph routes back to the agent node.

Agent sees the result and requests another tool if needed.

The loop ends when there is no more tool call.

Demo 2 — HITL

Enter:

Reserve 1 unit of product 2.

The graph pauses before reserve_product_tool executes.

You will see:

HUMAN APPROVAL REQUIRED
{
  "type": "human_approval_required",
  "tool": "reserve_product_tool",
  "arguments": {
    "product_id": 2,
    "quantity": 1
  }
}

Type:

approve

to continue.

Type:

reject

to return a controlled rejection to the agent.

What students should notice

Agent loop

The graph contains an actual cycle:

agent → execute_tool → agent

Harness

The model never calls reserve_product() directly. The request passes through the harness first.

HITL

The human approval is between request and execution, not after the write has already happened.

Failure boundary

Tool exceptions are converted to a structured error message instead of crashing the whole agent loop.

State

The graph state carries messages, iteration count, tool-call count, and user role. LangGraph checkpointing makes the interrupt/resume flow possible in this demo.

Recommended classroom order

1. Draw the graph first

START
 ↓
Agent
 ↓
Tool call?
 ├─ No → END
 └─ Yes
      ↓
   Harness
      ↓
   Approval?
   ├─ No → Tool
   └─ Yes → Human → Tool / Reject
      ↓
   Tool result
      ↓
    Agent
      ↺

2. Run a read operation

Find the cheapest laptop currently in stock.

Ask:

Who decided to call check_stock?

Answer: the model.

Who decided whether that call was allowed to execute?

Answer: the harness/application.

3. Run a write operation

Reserve 1 unit of product 2.

Ask:

Has the reservation happened when the model emits the tool call?

No. It only requested the action.

Where did execution stop for approval?

At the harness/HITL gate.

4. Reject the action

Type reject.

Ask:

Did the program crash?

No. The rejection became a structured observation that returned to the agent.

Important teaching distinction

Do not describe LangGraph itself as the harness.

In this demo:

LangGraph = orchestration/state/graph framework
Harness   = application control policy

The graph gives us nodes, edges, state, checkpointing, and interrupt/resume. The harness decides what actions are allowed, validated, approved, and executed.

Why this is a useful final pipeline

The same project now contains the whole progression:

Tool
 ↓
Tool calling
 ↓
Structured tool interface
 ↓
Agent loop
 ↓
Safety boundary
 ↓
Harness
 ↓
LangGraph orchestration
 ↓
HITL

The central sentence to leave students with:

The model decides what it wants to do; the application controls what it is allowed to do.