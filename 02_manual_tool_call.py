import json
import os

from dotenv import load_dotenv
from ollama import Client

from tools import search_products, check_stock, get_product

load_dotenv()

client = Client(host=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
model = os.getenv("LLM_MODEL", "qwen3:8b")

tools = [search_products, check_stock, get_product]

available_functions = {
    "search_products": search_products,
    "check_stock": check_stock,
    "get_product": get_product,
}

messages = [{
    "role": "user",
    "content": "Find the cheapest Laptop that is currently in stock.",
}]

response = client.chat(
    model=model,
    messages=messages,
    tools=tools,
)

message = response.message
print("MODEL TOOL REQUEST")

if not message.tool_calls:
    print(message.content)
else:
    for call in message.tool_calls:
        name = call.function.name
        arguments = call.function.arguments

        print("Tool:", name)
        print("Arguments:", json.dumps(arguments, indent=2))

        function = available_functions.get(name)
        if function is None:
            result = {"error": "Tool not allowed"}
        else:
            result = function(**arguments)

        print("Result:", result)
