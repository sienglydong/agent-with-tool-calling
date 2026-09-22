import os
from typing import Literal

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from tools import (
    search_products as db_search_products,
    check_stock as db_check_stock,
    get_product as db_get_product,
)

load_dotenv()

model_name = os.getenv("LLM_MODEL", "qwen3:8b")
ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


@tool
def search_products(category: str):
    """Search products by category, cheapest first."""
    return db_search_products(category)


@tool
def check_stock(product_id: int):
    """Check current stock for a product."""
    return db_check_stock(product_id)


@tool
def get_product(product_id: int):
    """Get product details by product ID."""
    return db_get_product(product_id)


model = ChatOllama(
    model=model_name,
    base_url=ollama_base_url,
    temperature=0,
)

tools = [search_products, check_stock, get_product]
bound_model = model.bind_tools(tools)

def agent_node(state: MessagesState):
    response = bound_model.invoke(state["messages"])
    return {"messages": [response]}

tool_node = ToolNode(tools)

def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return END

builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        END: END,
    },
)
builder.add_edge("tools", "agent")

graph = builder.compile()

result = graph.invoke({
    "messages": [{
        "role": "user",
        "content": "Find the cheapest laptop that is currently in stock.",
    }]
})

print(result["messages"][-1].content)
