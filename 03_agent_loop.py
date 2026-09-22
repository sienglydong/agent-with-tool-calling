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
    "content": "Find the cheapest laptop that is currently in stock.",
}]

MAX_ITERATIONS = 10

for step in range(MAX_ITERATIONS):
    print(f"\n===== AGENT STEP {step + 1} =====")

    response = client.chat(
        model=model,
        messages=messages,
        tools=tools,
    )

    message = response.message
    messages.append(message)

    print("Tool calls:", message.tool_calls)

    if not message.tool_calls:
        print("\nFINAL ANSWER")
        print(message.content)
        break

    for call in message.tool_calls:
        tool_name = call.function.name
        arguments = call.function.arguments

        print("Tool:", tool_name)
        print("Arguments:", json.dumps(arguments))

        function = available_functions.get(tool_name)

        if function is None:
            result = {"error": "Tool not allowed"}
        else:
            try:
                result = function(**arguments)
            except Exception:
                result = {"error": "Tool execution failed"}

        print("Result:", result)

        messages.append({
            "role": "tool",
            "tool_name": tool_name,
            "content": json.dumps(result),
        })
else:
    print("\nAgent stopped: maximum iterations reached.")
