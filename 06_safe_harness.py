import json
import os
from dataclasses import dataclass
from typing import Callable

from dotenv import load_dotenv
from ollama import Client

from tools import search_products, check_stock, get_product

load_dotenv()


@dataclass
class AgentHarness:
    client: Client
    model: str
    tools: list
    available_functions: dict[str, Callable]
    max_iterations: int = 10

    def validate(self, tool_name: str, arguments: dict):
        if tool_name in {"check_stock", "get_product"}:
            product_id = arguments.get("product_id")

            if not isinstance(product_id, int):
                return {"error": "product_id must be an integer"}

            if product_id <= 0:
                return {"error": "product_id must be greater than 0"}

        return None

    def execute(self, tool_name: str, arguments: dict):
        # 1. Allowlist
        function = self.available_functions.get(tool_name)
        if function is None:
            return {"error": "Tool not allowed"}

        # 2. Application validation
        validation_error = self.validate(tool_name, arguments)
        if validation_error:
            return validation_error

        # 3. Controlled execution
        try:
            return function(**arguments)
        except Exception:
            return {"error": "Tool execution failed"}

    def run(self, user_request: str):
        messages = [{
            "role": "user",
            "content": user_request,
        }]

        for step in range(self.max_iterations):
            print(f"\n===== HARNESS STEP {step + 1} =====")

            response = self.client.chat(
                model=self.model,
                messages=messages,
                tools=self.tools,
            )

            message = response.message
            messages.append(message)

            if not message.tool_calls:
                return message.content

            for call in message.tool_calls:
                tool_name = call.function.name
                arguments = call.function.arguments

                print("Requested:", tool_name)
                print("Arguments:", json.dumps(arguments))

                result = self.execute(tool_name, arguments)
                print("Controlled result:", result)

                messages.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": json.dumps(result),
                })

        return "Agent stopped: maximum iterations reached."


if __name__ == "__main__":
    harness = AgentHarness(
        client=Client(
            host=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ),
        model=os.getenv("LLM_MODEL", "qwen3:8b"),
        tools=[search_products, check_stock, get_product],
        available_functions={
            "search_products": search_products,
            "check_stock": check_stock,
            "get_product": get_product,
        },
        max_iterations=10,
    )

    print("\nFINAL ANSWER")
    print(
        harness.run(
            "Find the cheapest laptop that is currently in stock."
        )
    )

    print("\nSAFETY TEST 1")
    print(
        harness.execute(
            "check_stock",
            {"product_id": -1},
        )
    )

    print("\nSAFETY TEST 2")
    print(
        harness.execute(
            "delete_database",
            {},
        )
    )
