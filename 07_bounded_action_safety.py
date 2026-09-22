"""Practice 07: Bounded Actions & Workflow Safety

This practice turns the read-only shopping agent into a controlled write action.
It intentionally demonstrates the difference between:

1. A powerful capability (raw SQL / unrestricted execution)
2. A bounded tool (reserve_product)
3. A workflow control layer (allowlist, validation, permissions, limits, errors)

Run this first in DRY_RUN mode. Set DEMO_EXECUTE_WRITES=true only when you are
ready to demonstrate the real database update.
"""

import json
import os
from time import monotonic

from dotenv import load_dotenv

from tools import check_stock, reserve_product

load_dotenv()


ALLOWED_TOOLS = {
    "check_stock": check_stock,
    "reserve_product": reserve_product,
}

MAX_TOOL_CALLS = 6
MAX_RESERVATIONS = 1
MAX_RETRIES = 1
TOOL_TIMEOUT_SECONDS = 5
DEMO_EXECUTE_WRITES = os.getenv("DEMO_EXECUTE_WRITES", "false").lower() == "true"


class SafeWorkflow:
    def __init__(self, user_role: str = "customer"):
        self.user_role = user_role
        self.tool_calls = 0
        self.reservation_count = 0

    def validate_request(self, tool_name: str, arguments: dict):
        """Application-level validation and business rules."""
        if tool_name not in ALLOWED_TOOLS:
            return {"status": "error", "error_code": "TOOL_NOT_ALLOWED"}

        if tool_name == "check_stock":
            product_id = arguments.get("product_id")
            if not isinstance(product_id, int) or product_id <= 0:
                return {
                    "status": "error",
                    "error_code": "INVALID_PRODUCT_ID",
                    "message": "product_id must be a positive integer",
                }

        if tool_name == "reserve_product":
            # Authorization is a workflow policy, not a model decision.
            if self.user_role not in {"customer", "admin"}:
                return {
                    "status": "error",
                    "error_code": "PERMISSION_DENIED",
                    "message": "This user role is not allowed to reserve products",
                }

            if self.reservation_count >= MAX_RESERVATIONS:
                return {
                    "status": "error",
                    "error_code": "RESERVATION_LIMIT",
                    "message": "Only one reservation is allowed in this workflow run",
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

    def execute(self, tool_name: str, arguments: dict):
        """Gate every action before it reaches the capability."""
        self.tool_calls += 1

        if self.tool_calls > MAX_TOOL_CALLS:
            return {
                "status": "error",
                "error_code": "TOOL_CALL_LIMIT",
                "message": "Maximum tool calls reached for this run",
            }

        validation_error = self.validate_request(tool_name, arguments)
        if validation_error:
            return validation_error

        # Demo safety switch: the code path exists, but writes stay off by default.
        if tool_name == "reserve_product" and not DEMO_EXECUTE_WRITES:
            return {
                "status": "dry_run",
                "message": "Reservation validated but not executed. Set DEMO_EXECUTE_WRITES=true to enable the write.",
                "requested": arguments,
            }

        function = ALLOWED_TOOLS[tool_name]

        for attempt in range(MAX_RETRIES + 1):
            started = monotonic()
            try:
                result = function(**arguments)
            except Exception:
                result = {
                    "status": "error",
                    "error_code": "TOOL_EXECUTION_FAILED",
                    "message": "Tool execution failed safely",
                }

            elapsed = monotonic() - started
            if elapsed > TOOL_TIMEOUT_SECONDS:
                return {
                    "status": "error",
                    "error_code": "TOOL_TIMEOUT",
                    "message": "Tool exceeded the workflow timeout",
                }

            # Retry only an execution failure, not business-rule errors.
            if result.get("error_code") == "TOOL_EXECUTION_FAILED" and attempt < MAX_RETRIES:
                continue

            if tool_name == "reserve_product" and result.get("status") in {"success", "dry_run"}:
                self.reservation_count += 1

            return result

        return {
            "status": "error",
            "error_code": "RETRY_LIMIT",
            "message": "Retry limit reached",
        }


def print_step(title: str, value):
    print(f"\n--- {title} ---")
    print(json.dumps(value, indent=2))


def main():
    flow = SafeWorkflow()

    print("PRACTICE 07 — BOUNDED ACTIONS & WORKFLOW SAFETY")
    print(f"DEMO_EXECUTE_WRITES={DEMO_EXECUTE_WRITES}")

    # 1. A safe read: low-risk tool.
    print_step(
        "1. READ ACTION",
        flow.execute("check_stock", {"product_id": 2}),
    )

    # 2. A malformed request: validation stops it before execution.
    print_step(
        "2. INVALID REQUEST",
        flow.execute("reserve_product", {"product_id": 2, "quantity": 99}),
    )

    # 3. A powerful but unapproved capability: blocked by the allowlist.
    print_step(
        "3. UNRESTRICTED CAPABILITY BLOCKED",
        flow.execute("execute_sql", {"query": "DROP TABLE inventory"}),
    )

    # 4. A valid write request: bounded by quantity + reservation limits.
    print_step(
        "4. BOUNDED WRITE ACTION",
        flow.execute("reserve_product", {"product_id": 2, "quantity": 1}),
    )

    # 5. Recovery example: the caller receives a structured error instead of a crash.
    print_step(
        "5. FAILURE BECOMES AN OBSERVATION",
        flow.execute("reserve_product", {"product_id": 999999, "quantity": 1}),
    )

    # 6. Permission is another boundary. The model cannot grant itself access.
    viewer_flow = SafeWorkflow(user_role="viewer")
    print_step(
        "6. PERMISSION BOUNDARY",
        viewer_flow.execute("reserve_product", {"product_id": 2, "quantity": 1}),
    )

    # Show the workflow-level call budget separately.
    budget_flow = SafeWorkflow()
    for i in range(MAX_TOOL_CALLS + 1):
        result = budget_flow.execute("check_stock", {"product_id": 2})
        if result.get("error_code") == "TOOL_CALL_LIMIT":
            print_step("7. WORKFLOW TOOL-CALL LIMIT", result)
            break

    print("\nTEACHING CHECK")
    print("- Which check happened before the tool executed?")
    print("- Which rule limited the business action?")
    print("- Which line blocks an unapproved tool?")
    print("- Which limit bounds the whole workflow?")
    print("- How can the agent recover from OUT_OF_STOCK or another structured error?")


if __name__ == "__main__":
    main()
