# Topic 07 — Continuous Agent Practice Lab

This is one continuous shopping/product agent. Each stage builds on the previous stage.

Project task:
Find the cheapest laptop that is currently in stock.

The lab is model-agnostic. The examples use Ollama by default because it is convenient for local practice, but change the model/provider as needed.

Base environment:
- Python
- PostgreSQL
- An LLM with tool-calling support
- LangChain / LangGraph for later stages

Install:
pip install -U ollama psycopg2-binary python-dotenv
pip install -U langchain langchain-ollama langgraph

Run stages in order:
1. 01_basic_tools.py
2. 02_manual_tool_call.py
3. 03_agent_loop.py
4. 04_langchain_agent.py
5. 05_langgraph_agent.py
6. 06_safe_harness.py
