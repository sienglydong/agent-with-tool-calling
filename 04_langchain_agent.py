import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain.tools import tool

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

agent = create_agent(
    model=model,
    tools=[search_products, check_stock, get_product],
    system_prompt=(
        "You are a shopping assistant. "
        "Use tools for product information and inventory. "
        "Never invent stock information."
    ),
)

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "Find the cheapest laptop that is currently in stock.",
    }]
})

print(result["messages"][-1].content)
