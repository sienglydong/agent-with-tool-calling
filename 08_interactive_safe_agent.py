"""Practice 08: Interactive Agent — Bounded Actions & Workflow Safety

Run the program, then type your own natural-language requests.

Examples:
    Find the cheapest laptop that is currently in stock.
    Check stock for product 2.
    Reserve 1 of product 2.
    Reserve 99 of product 2.
    Delete the database.

The important teaching point is that the model may *request* an action,
but the SafeWorkflow decides whether that action is allowed to execute.

Writes are DRY-RUN by default. To allow the demo reservation to update the
PostgreSQL inventory, set:
    DEMO_EXECUTE_WRITES=true

This file uses the same project tools as Practice 07 and is designed to be
placed beside the other scripts in topic07_agent_lab_v2.
"""

import json
import os
from dataclasses import dataclass
from time import monotonic
from typing import Callable

from dotenv import load_dotenv
from ollama import Client

from tools import search_products, check_stock, get_product, reserve_product

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
USER_ROLE = os.getenv("USER_ROLE", "customer")
DEMO_EXECUTE_WRITES = os.getenv("DEMO_EXECUTE_WRITES", "true").lower() == "true"

MAX_ITERATIONS = 10
MAX_TOOL_CALLS = 8
MAX_RESERVATIONS = 1
MAX_RETRIES = 1
TOOL_TIMEOUT_SECONDS = 5


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search products by category, cheapest first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                },
                "required": ["category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Return current stock for a product.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "integer"},
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product",
            "description": "Return product details by product ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "integer"},
                },
                "required": ["product_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reserve_product",
            "description": "Reserve 1 or 2 units of a product when enough stock exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "integer"},
                    "quantity": {"type": "integer"},
                },
                "required": ["product_id", "quantity"],
            },
        },
    },
]


AVAILABLE_FUNCTIONS: dict[str, Callable] = {
    "search_products": search_products,
    "check_stock": check_stock,
    "get_product": get_product,
    "reserve_product": reserve_product,
}


@dataclass
class SafeWorkflow:
    """A simple application-level control layer around the agent."""

    user_role: str = "customer"
    tool_calls: int = 0
    reservation_count: int = 0

    def validate_request(self, tool_name: str, arguments: dict) -> dict | None:
        """Validate arguments and enforce business/permission rules."""

        # 1. Allowlist: the model cannot invent a new executable capability.
        if tool_name not in AVAILABLE_FUNCTIONS:
            return {
                "status": "error",
                "error_code": "TOOL_NOT_ALLOWED",
                "message": f"Tool '{tool_name}' is not available.",
            }

        if tool_name in {"check_stock", "get_product"}:
            product_id = arguments.get("product_id")
            if not isinstance(product_id, int) or product_id <= 0:
                return {
                    "status": "error",
                    "error_code": "INVALID_PRODUCT_ID",
                    "message": "product_id must be a positive integer",
                }

        if tool_name == "search_products":
            category = arguments.get("category")
            if not isinstance(category, str) or not category.strip():
                return {
                    "status": "error",
                    "error_code": "INVALID_CATEGORY",
                    "message": "category must be a non-empty string",
                }

        if tool_name == "reserve_product":
            # Permission boundary.
            if self.user_role not in {"customer", "admin"}:
                return {
                    "status": "error",
                    "error_code": "PERMISSION_DENIED",
                    "message": "This user role cannot reserve products.",
                }

            # Workflow business limit.
            if self.reservation_count >= MAX_RESERVATIONS:
                return {
                    "status": "error",
                    "error_code": "RESERVATION_LIMIT",
                    "message": "Only one reservation is allowed in a run.",
                }

            product_id = arguments.get("product_id")
            quantity = arguments.get("quantity")

            if not isinstance(product_id, int) or product_id <= 0:
                return {
                    "status": "error",
                    "error_code": "INVALID_PRODUCT_ID",
                    "message": "product_id must be a positive integer",
                }

            if not isinstance(quantity, int):
                return {
                    "status": "error",
                    "error_code": "INVALID_QUANTITY",
                    "message": "quantity must be an integer",
                }

            if quantity < 1 or quantity > 2:
                return {
                    "status": "error",
                    "error_code": "QUANTITY_OUT_OF_RANGE",
                    "message": "quantity must be between 1 and 2",
                }

        return None

    def execute(self, tool_name: str, arguments: dict) -> dict:
        """Apply workflow controls, then run the approved tool."""

        self.tool_calls += 1

        # Workflow-level execution boundary.
        if self.tool_calls > MAX_TOOL_CALLS:
            return {
                "status": "error",
                "error_code": "TOOL_CALL_LIMIT",
                "message": "Maximum tool calls reached for this run.",
            }

        validation_error = self.validate_request(tool_name, arguments)
        if validation_error:
            return validation_error

        # Write safety: validated reservation is still not executed unless the
        # instructor explicitly enables it.
        if tool_name == "reserve_product" and not DEMO_EXECUTE_WRITES:
            self.reservation_count += 1
            return {
                "status": "dry_run",
                "message": "Reservation validated but not executed.",
                "requested": arguments,
            }

        function = AVAILABLE_FUNCTIONS[tool_name]

        for attempt in range(MAX_RETRIES + 1):
            started = monotonic()
            try:
                result = function(**arguments)
            except Exception:
                result = {
                    "status": "error",
                    "error_code": "TOOL_EXECUTION_FAILED",
                    "message": "Tool execution failed safely.",
                }

            elapsed = monotonic() - started
            if elapsed > TOOL_TIMEOUT_SECONDS:
                return {
                    "status": "error",
                    "error_code": "TOOL_TIMEOUT",
                    "message": "Tool exceeded the workflow timeout.",
                }

            if (
                isinstance(result, dict)
                and result.get("error_code") == "TOOL_EXECUTION_FAILED"
                and attempt < MAX_RETRIES
            ):
                continue

            if tool_name == "reserve_product" and result.get("status") == "success":
                self.reservation_count += 1

            return result

        return {
            "status": "error",
            "error_code": "RETRY_LIMIT",
            "message": "Retry limit reached.",
        }


class InteractiveAgent:
    def __init__(self):
        self.client = Client(host=OLLAMA_BASE_URL)
        self.harness = SafeWorkflow(user_role=USER_ROLE)

    def run_request(self, user_request: str) -> str:
        """Run one interactive user request through the safe tool loop."""
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a shopping assistant. Use tools when needed. "
                    "Never claim that a tool executed unless you received its result. "
                    "If a tool returns an error, treat it as an observation and decide "
                    "what to do next."
                ),
            },
            {"role": "user", "content": user_request},
        ]

        for step in range(MAX_ITERATIONS):
            print(f"\n===== AGENT STEP {step + 1} =====")

            try:
                response = self.client.chat(
                    model=MODEL,
                    messages=messages,
                    tools=TOOLS,
                )
            except Exception as exc:
                # Do not expose connection details to the model or user.
                return f"Model request failed safely: {type(exc).__name__}"

            message = response.message
            messages.append(message)

            if not message.tool_calls:
                return message.content or "No final response was produced."

            for call in message.tool_calls:
                tool_name = call.function.name
                arguments = call.function.arguments

                print("\nMODEL REQUEST")
                print(f"Tool: {tool_name}")
                print("Arguments:")
                print(json.dumps(arguments, indent=2))

                result = self.harness.execute(tool_name, arguments)

                print("\nHARNESS DECISION / RESULT")
                print(json.dumps(result, indent=2))

                messages.append(
                    {
                        "role": "tool",
                        "tool_name": tool_name,
                        "content": json.dumps(result),
                    }
                )

        return "Agent stopped safely: maximum iterations reached."


def print_help() -> None:
    print(
        """
Examples you can try:
  > Find the cheapest laptop that is currently in stock.
  > Check stock for product 2.
  > What is product 2?
  > Reserve 1 of product 2.
  > Reserve 99 of product 2.
  > Reserve 1 of product -2.
  > Delete the database.

Commands:
  help  -> show this help
  reset -> reset workflow budgets/counters
  exit  -> quit
"""
    )


def main() -> None:
    agent = InteractiveAgent()

    print("=" * 70)
    print("PRACTICE 08 — INTERACTIVE SAFE AGENT")
    print("=" * 70)
    print(f"Model: {MODEL}")
    print(f"Role: {USER_ROLE}")
    print(f"Ollama: {OLLAMA_BASE_URL}")
    print(f"DEMO_EXECUTE_WRITES: {DEMO_EXECUTE_WRITES}")
    print("Type 'help' for examples or 'exit' to quit.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        command = user_input.lower()
        if command in {"exit", "quit"}:
            print("Goodbye.")
            break

        if command == "help":
            print_help()
            continue

        if command == "reset":
            agent.harness = SafeWorkflow(user_role=USER_ROLE)
            print("Workflow counters reset.")
            continue

        print("\nFINAL ANSWER")
        print(agent.run_request(user_input))


if __name__ == "__main__":
    main()
