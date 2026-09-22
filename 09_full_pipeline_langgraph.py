"""Practice 10 — Full LangGraph Agent Pipeline for Session 2.

This demo extends the Session 1 pipeline with:
    - read tools
    - write tools
    - destructive tools
    - risk classification
    - harness validation and permission checks
    - human approval for all state-changing actions
    - structured failure boundaries
    - agent loop and LangGraph orchestration
    - configurable workflow budgets

Architecture:
    User -> Agent -> Harness -> (HITL when required) -> Tool -> DB -> Agent

All tool implementations live in tools.py. The write tools are dry-run by
default. Set DEMO_EXECUTE_WRITES=true to make actual database changes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from tools import (
    buy_product,
    check_stock,
    delete_product,
    edit_product,
    get_product,
    reserve_product,
    search_products,
)

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "10"))
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "10"))
USER_ROLE = os.getenv("USER_ROLE", "customer").lower()


# ---------------------------------------------------------------------------
# 1. TOOL INTERFACE
# ---------------------------------------------------------------------------

@tool
def search_products_tool(category: str) -> list[dict[str, Any]]:
    """Search products by category, sorted from lowest price to highest."""
    return search_products(category)


@tool
def check_stock_tool(product_id: int) -> dict[str, Any]:
    """Return current stock for a product ID."""
    return check_stock(product_id)


@tool
def get_product_tool(product_id: int) -> dict[str, Any]:
    """Return product details for a product ID."""
    return get_product(product_id)


@tool
def reserve_product_tool(product_id: int, quantity: int) -> dict[str, Any]:
    """Reserve 1 or 2 units of a product. Requires human approval."""
    return reserve_product(product_id, quantity)


@tool
def buy_product_tool(product_id: int, quantity: int) -> dict[str, Any]:
    """Buy 1 or 2 units of a product. This changes inventory and requires human approval."""
    return buy_product(product_id, quantity)


@tool
def edit_product_tool(
    product_id: int,
    field: Literal["name", "category", "price"],
    value: str,
) -> dict[str, Any]:
    """Edit exactly one product field (name, category, or price). Requires admin role and human approval."""
    return edit_product(product_id, field, value)


@tool
def delete_product_tool(product_id: int) -> dict[str, Any]:
    """Delete a product and its inventory row. Destructive; requires admin role and human approval."""
    return delete_product(product_id)


TOOLS = [
    search_products_tool,
    check_stock_tool,
    get_product_tool,
    reserve_product_tool,
    buy_product_tool,
    edit_product_tool,
    delete_product_tool,
]
TOOL_BY_NAME = {t.name: t for t in TOOLS}

READ_ONLY_TOOLS = frozenset({
    "search_products_tool",
    "check_stock_tool",
    "get_product_tool",
})
WRITE_TOOLS = frozenset({
    "reserve_product_tool",
    "buy_product_tool",
    "edit_product_tool",
})
DESTRUCTIVE_TOOLS = frozenset({
    "delete_product_tool",
})
APPROVAL_TOOLS = WRITE_TOOLS | DESTRUCTIVE_TOOLS


# ---------------------------------------------------------------------------
# 2. STATE
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    messages: list[AnyMessage]
    iteration: int
    tool_call_count: int
    user_role: str


# ---------------------------------------------------------------------------
# 3. HARNESS
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentHarness:
    allowed_tools: frozenset[str]
    max_tool_calls: int
    user_role: str

    def risk_level(self, tool_name: str) -> str:
        if tool_name in DESTRUCTIVE_TOOLS:
            return "DESTRUCTIVE"
        if tool_name in WRITE_TOOLS:
            return "WRITE"
        return "READ"

    def validate(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any] | None:
        # Gate 1: allowlist
        if tool_name not in self.allowed_tools:
            return {
                "status": "error",
                "error_code": "TOOL_NOT_ALLOWED",
                "message": f"Tool '{tool_name}' is not allowed.",
            }

        # Gate 2: schema/business validation
        if tool_name == "search_products_tool":
            category = args.get("category")
            if not isinstance(category, str) or not category.strip():
                return {
                    "status": "error",
                    "error_code": "INVALID_CATEGORY",
                    "message": "category must be a non-empty string.",
                }

        if tool_name in {
            "check_stock_tool",
            "get_product_tool",
            "reserve_product_tool",
            "buy_product_tool",
            "edit_product_tool",
            "delete_product_tool",
        }:
            product_id = args.get("product_id")
            if not isinstance(product_id, int) or product_id <= 0:
                return {
                    "status": "error",
                    "error_code": "INVALID_PRODUCT_ID",
                    "message": "product_id must be a positive integer.",
                }

        # Gate 3: role permissions
        if tool_name in {"edit_product_tool", "delete_product_tool"}:
            if self.user_role != "admin":
                return {
                    "status": "error",
                    "error_code": "PERMISSION_DENIED",
                    "message": "Admin role is required for this action.",
                }

        if tool_name in {"reserve_product_tool", "buy_product_tool"}:
            if self.user_role not in {"customer", "admin"}:
                return {
                    "status": "error",
                    "error_code": "PERMISSION_DENIED",
                    "message": "This user role cannot perform purchase actions.",
                }

            quantity = args.get("quantity")
            if not isinstance(quantity, int) or quantity < 1 or quantity > 2:
                return {
                    "status": "error",
                    "error_code": "QUANTITY_OUT_OF_RANGE",
                    "message": "quantity must be an integer from 1 to 2.",
                }

        if tool_name == "edit_product_tool":
            if args.get("field") not in {"name", "category", "price"}:
                return {
                    "status": "error",
                    "error_code": "FIELD_NOT_ALLOWED",
                    "message": "Only name, category, or price may be edited.",
                }
            if not isinstance(args.get("value"), str) or not args["value"].strip():
                return {
                    "status": "error",
                    "error_code": "INVALID_EDIT_VALUE",
                    "message": "Edit value must be a non-empty string.",
                }

        return None

    def needs_approval(self, tool_name: str) -> bool:
        return tool_name in APPROVAL_TOOLS

    def normalize_result(self, value: Any) -> str:
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except TypeError:
            return json.dumps({"status": "success", "data": str(value)})

    def execute(self, tool_name: str, args: dict[str, Any], current_count: int) -> tuple[str, int]:
        next_count = current_count + 1
        if next_count > self.max_tool_calls:
            return self.normalize_result({
                "status": "error",
                "error_code": "TOOL_CALL_LIMIT",
                "message": "Maximum tool calls reached for this run.",
            }), next_count

        validation_error = self.validate(tool_name, args)
        if validation_error:
            return self.normalize_result(validation_error), next_count

        function = TOOL_BY_NAME[tool_name]
        try:
            raw_result = function.invoke(args)
        except Exception:
            raw_result = {
                "status": "error",
                "error_code": "TOOL_EXECUTION_FAILED",
                "message": "Tool execution failed safely.",
            }
        return self.normalize_result(raw_result), next_count


# ---------------------------------------------------------------------------
# 4. MODEL
# ---------------------------------------------------------------------------

model = ChatOllama(
    model=MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)
bound_model = model.bind_tools(TOOLS)

SYSTEM_PROMPT = """
You are a shopping and product-management assistant operating inside a controlled application.

Rules:
- Use read-only tools for live product/stock information.
- Never invent IDs, stock values, product details, or purchase results.
- State-changing actions are never proof of completion until a tool result confirms them.
- reserve_product_tool and buy_product_tool change state and may require human approval.
- edit_product_tool and delete_product_tool require admin permission and human approval.
- After every tool result, inspect the result and decide the next step.
- If a tool returns an error, treat it as an observation and recover or stop rather than inventing success.
- Do not repeat a rejected destructive action automatically.
- Stop when the user's goal is satisfied.
"""


# ---------------------------------------------------------------------------
# 5. GRAPH NODES
# ---------------------------------------------------------------------------

def agent_node(state: AgentState) -> dict[str, Any]:
    response = bound_model.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        *state.get("messages", []),
    ])
    next_iteration = state.get("iteration", 0) + 1

    print(f"\n[AGENT] iteration={next_iteration}")
    if isinstance(response, AIMessage) and response.tool_calls:
        call = response.tool_calls[0]
        print(f"[MODEL REQUEST] {call['name']}({json.dumps(call.get('args', {}), ensure_ascii=False)})")
    else:
        print("[MODEL RESPONSE] final answer ready")

    return {
        "messages": [response],
        "iteration": next_iteration,
    }


def route_after_agent(state: AgentState) -> str:
    if state.get("iteration", 0) >= MAX_ITERATIONS:
        return END
    messages = state.get("messages", [])
    if not messages:
        return END
    last_message = messages[-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "execute_tool"
    return END


def build_preview(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Build a human-readable preview without executing the requested write."""
    product_id = args.get("product_id")
    preview: dict[str, Any] = {
        "risk": "DESTRUCTIVE" if tool_name in DESTRUCTIVE_TOOLS else "WRITE",
        "tool": tool_name,
        "arguments": args,
    }

    if isinstance(product_id, int) and product_id > 0:
        # Reuse safe read capability for richer approval context.
        try:
            product = get_product(product_id)
            stock = check_stock(product_id)
            preview["product"] = product
            preview["stock"] = stock
        except Exception:
            preview["product"] = {"status": "error", "message": "Preview lookup failed safely."}

    if tool_name == "buy_product_tool":
        quantity = args.get("quantity")
        if isinstance(preview.get("product"), dict) and isinstance(quantity, int):
            price = preview["product"].get("price")
            if isinstance(price, (int, float)):
                preview["estimated_total"] = float(price) * quantity

    return preview


def execute_tool_node(state: AgentState):
    messages = state.get("messages", [])
    last_message = messages[-1]

    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return {
            "messages": [ToolMessage(
                content=json.dumps({
                    "status": "error",
                    "error_code": "NO_TOOL_CALL",
                    "message": "No tool call was found.",
                }),
                tool_call_id="missing",
            )]
        }

    if len(last_message.tool_calls) != 1:
        tool_call_id = last_message.tool_calls[0]["id"]
        return {
            "messages": [ToolMessage(
                content=json.dumps({
                    "status": "error",
                    "error_code": "MULTIPLE_TOOL_CALLS_NOT_ALLOWED",
                    "message": "This teaching harness allows one tool call per iteration.",
                }),
                tool_call_id=tool_call_id,
            )],
            "tool_call_count": state.get("tool_call_count", 0) + 1,
        }

    call = last_message.tool_calls[0]
    tool_name = call["name"]
    args = call.get("args", {})
    tool_call_id = call["id"]

    harness = AgentHarness(
        allowed_tools=frozenset(TOOL_BY_NAME.keys()),
        max_tool_calls=MAX_TOOL_CALLS,
        user_role=state.get("user_role", USER_ROLE),
    )

    print(f"[HARNESS] risk={harness.risk_level(tool_name)} tool={tool_name}")
    print(f"[HARNESS] args={json.dumps(args, ensure_ascii=False)}")

    validation_error = harness.validate(tool_name, args)
    if validation_error:
        print(f"[HARNESS] REJECTED before execution: {validation_error['error_code']}")
        return {
            "messages": [ToolMessage(
                content=harness.normalize_result(validation_error),
                tool_call_id=tool_call_id,
            )],
            "tool_call_count": state.get("tool_call_count", 0) + 1,
        }

    if harness.needs_approval(tool_name):
        preview = build_preview(tool_name, args)
        approval_request = {
            "type": "human_approval_required",
            "message": "A state-changing action requires human approval before execution.",
            **preview,
        }
        print("\n[HITL] PAUSED before tool execution")
        decision = interrupt(approval_request)
        normalized = str(decision.get("decision", "") if isinstance(decision, dict) else decision).strip().lower()

        if normalized not in {"approve", "approved", "yes", "y"}:
            rejection = {
                "status": "rejected",
                "error_code": "HUMAN_REJECTED",
                "message": "Human reviewer rejected the action. Do not retry it automatically.",
                "requested": args,
            }
            print("[HITL] REJECTED by human")
            return {
                "messages": [ToolMessage(
                    content=harness.normalize_result(rejection),
                    tool_call_id=tool_call_id,
                )],
                "tool_call_count": state.get("tool_call_count", 0) + 1,
            }

        print("[HITL] APPROVED by human")

    print("[HARNESS] executing within bounded policy")
    serialized, new_count = harness.execute(
        tool_name,
        args,
        state.get("tool_call_count", 0),
    )
    print(f"[TOOL RESULT] {serialized}")

    return {
        "messages": [ToolMessage(content=serialized, tool_call_id=tool_call_id)],
        "tool_call_count": new_count,
    }


# ---------------------------------------------------------------------------
# 6. GRAPH
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("execute_tool", execute_tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent)
    graph.add_edge("execute_tool", "agent")
    return graph.compile(checkpointer=InMemorySaver())


# ---------------------------------------------------------------------------
# 7. RUNNER
# ---------------------------------------------------------------------------

def run_request(graph, user_input: str, thread_id: str = "topic07-session2") -> None:
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: AgentState = {
        "messages": [HumanMessage(content=user_input)],
        "iteration": 0,
        "tool_call_count": 0,
        "user_role": USER_ROLE,
    }

    result = graph.invoke(initial_state, config=config)

    while result.get("__interrupt__"):
        interrupt_obj = result["__interrupt__"][0]
        payload = getattr(interrupt_obj, "value", interrupt_obj)
        print("\n" + "=" * 70)
        print("HUMAN APPROVAL REQUIRED")
        print("=" * 70)
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        print("\nType: approve / reject")
        decision = input("> ").strip()
        result = graph.invoke(Command(resume=decision), config=config)

    print("\n" + "=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)
    messages = result.get("messages", [])
    if messages:
        print(messages[-1].content)
    print(f"\n[GRAPH] iterations={result.get('iteration', 0)} tool_calls={result.get('tool_call_count', 0)}")


def main():
    graph = build_graph()

    print("=" * 70)
    print("PRACTICE 10 — FULL LANGGRAPH SESSION 2 PIPELINE")
    print("=" * 70)
    print(f"Model: {MODEL}")
    print(f"Ollama: {OLLAMA_BASE_URL}")
    print(f"User role: {USER_ROLE}")
    print(f"Writes enabled: {os.getenv('DEMO_EXECUTE_WRITES', 'true')}")
    print()
    print("Try these requests:")
    print('  Find the cheapest laptop currently in stock.')
    print('  Buy 1 unit of product 2.')
    print('  Reserve 1 unit of product 2.')
    print('  Edit product 2 price to 599.')
    print('  Delete product 10.')
    print("  Type exit to quit.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if user_input:
            run_request(graph, user_input)


if __name__ == "__main__":
    main()