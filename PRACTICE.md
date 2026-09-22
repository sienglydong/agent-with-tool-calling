# Practice Order

## 1. Basic tools
python 01_basic_tools.py

This is NOT an agent yet.

## 2. One tool call
python 02_manual_tool_call.py

Observe:
LLM → structured request → Python executes → result

## 3. Agent loop
python 03_agent_loop.py

Observe:
LLM → tool → result → LLM → next tool → ... → final answer

Change database state:

UPDATE inventory SET stock = 10 WHERE product_id = 1;

Run again and observe the recommendation change.

## 4. LangChain abstraction
python 04_langchain_agent.py

Ask:
- What did LangChain hide?
- Where is the tool?
- Where is the loop?

## 5. LangGraph
python 05_langgraph_agent.py

Draw:

START
  ↓
Agent Node
  ↓
Tool call?
  ├── No → END
  └── Yes
        ↓
      Tools
        ↓
      Agent

## 6. Harness
python 06_safe_harness.py

Test:
- check_stock(-1)
- delete_database

Ask:
- Who rejected the request?
- Where is the allowlist?
- Where is validation?
- Where is the iteration limit?

## Optional next exercise
Add a harmless read-only tool:
list_categories()

Then add it to:
- tools
- available_functions
- the LangChain agent
- the LangGraph ToolNode

The point is to extend the SAME project rather than create a new example.
