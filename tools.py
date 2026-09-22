from db import get_connection

def search_products(category: str):
    """Search products by category, cheapest first."""
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, name, price
                FROM products
                WHERE lower(category) = %s
                ORDER BY price ASC
                """,
                (category,),
            )
            rows = cursor.fetchall()

        return [
            {"id": row[0], "name": row[1], "price": float(row[2])}
            for row in rows
        ]
    finally:
        conn.close()


def check_stock(product_id: int):
    """Return current stock for a product."""
    if product_id <= 0:
        return {"error": "product_id must be greater than 0"}

    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT stock
                FROM inventory
                WHERE product_id = %s
                """,
                (product_id,),
            )
            row = cursor.fetchone()

        if row is None:
            return {"product_id": product_id, "stock": 0}

        return {"product_id": product_id, "stock": row[0]}
    finally:
        conn.close()


def get_product(product_id: int):
    """Return product details by product ID."""
    if product_id <= 0:
        return {"error": "product_id must be greater than 0"}

    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, name, category, price
                FROM products
                WHERE id = %s
                """,
                (product_id,),
            )
            row = cursor.fetchone()

        if row is None:
            return {"error": "Product not found"}

        return {
            "id": row[0],
            "name": row[1],
            "category": row[2],
            "price": float(row[3]),
        }
    finally:
        conn.close()


def reserve_product(product_id: int, quantity: int):
    """Reserve a limited quantity of a product if enough stock exists.

    This is a write action used in Practice 07 to demonstrate bounded actions.
    """
    if not isinstance(product_id, int):
        return {"status": "error", "error_code": "INVALID_PRODUCT_ID", "message": "product_id must be an integer"}

    if product_id <= 0:
        return {"status": "error", "error_code": "INVALID_PRODUCT_ID", "message": "product_id must be greater than 0"}

    if not isinstance(quantity, int):
        return {"status": "error", "error_code": "INVALID_QUANTITY", "message": "quantity must be an integer"}

    # Business boundary: this demo only permits small reservations.
    if quantity < 1 or quantity > 2:
        return {
            "status": "error",
            "error_code": "QUANTITY_OUT_OF_RANGE",
            "message": "quantity must be between 1 and 2",
        }

    conn = get_connection()
    try:
        with conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT p.id, p.name, p.price, i.stock
                    FROM products p
                    JOIN inventory i ON i.product_id = p.id
                    WHERE p.id = %s
                    FOR UPDATE OF i
                    """,
                    (product_id,),
                )
                row = cursor.fetchone()

                if row is None:
                    return {
                        "status": "error",
                        "error_code": "PRODUCT_NOT_FOUND",
                        "message": "Product not found",
                    }

                product_id, name, price, stock = row

                if stock < quantity:
                    return {
                        "status": "error",
                        "error_code": "OUT_OF_STOCK",
                        "message": "Not enough stock available",
                        "product_id": product_id,
                        "available_stock": stock,
                    }

                new_stock = stock - quantity
                cursor.execute(
                    """
                    UPDATE inventory
                    SET stock = %s
                    WHERE product_id = %s
                    """,
                    (new_stock, product_id),
                )

                return {
                    "status": "success",
                    "product_id": product_id,
                    "product_name": name,
                    "quantity_reserved": quantity,
                    "remaining_stock": new_stock,
                    "unit_price": float(price),
                }
    finally:
        conn.close()

# ---------------------------------------------------------------------------
# Session 2 write/destructive tools
# ---------------------------------------------------------------------------

import os
from typing import Literal

from dotenv import load_dotenv

load_dotenv()
EXECUTE_WRITES = os.getenv("DEMO_EXECUTE_WRITES", "true").lower() == "true"

def _get_product_row(cursor, product_id: int):
    cursor.execute(
        """
        SELECT id, name, category, price
        FROM products
        WHERE id = %s
        """,
        (product_id,),
    )
    return cursor.fetchone()


def _get_stock_row(cursor, product_id: int):
    cursor.execute(
        """
        SELECT stock
        FROM inventory
        WHERE product_id = %s
        """,
        (product_id,),
    )
    return cursor.fetchone()


def buy_product(product_id: int, quantity: int) -> dict:
    """Buy 1 or 2 units of a product and record the purchase transaction."""
    if product_id <= 0:
        return {
            "status": "error",
            "error_code": "INVALID_PRODUCT_ID",
            "message": "product_id must be a positive integer.",
        }

    if quantity < 1 or quantity > 2:
        return {
            "status": "error",
            "error_code": "QUANTITY_OUT_OF_RANGE",
            "message": "quantity must be between 1 and 2 per purchase request.",
        }

    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            product = _get_product_row(cursor, product_id)
            if product is None:
                conn.rollback()
                return {
                    "status": "error",
                    "error_code": "PRODUCT_NOT_FOUND",
                    "message": "Product not found.",
                }

            stock_row = _get_stock_row(cursor, product_id)
            stock = stock_row[0] if stock_row else 0
            if stock < quantity:
                conn.rollback()
                return {
                    "status": "error",
                    "error_code": "OUT_OF_STOCK",
                    "message": "Not enough stock.",
                    "product_id": product_id,
                    "requested": quantity,
                    "available": stock,
                }

            total = float(product[3]) * quantity

            if not EXECUTE_WRITES:
                conn.rollback()
                return {
                    "status": "dry_run",
                    "message": "Purchase validated but not executed. Set DEMO_EXECUTE_WRITES=true to enable writes.",
                    "product": {
                        "id": product[0],
                        "name": product[1],
                        "price": float(product[3]),
                    },
                    "quantity": quantity,
                    "total": total,
                    "stock_before": stock,
                    "stock_after": stock - quantity,
                }

            cursor.execute(
                """
                INSERT INTO purchases (product_id, quantity, total_price)
                VALUES (%s, %s, %s)
                RETURNING id, purchased_at
                """,
                (product_id, quantity, total),
            )
            purchase_id, purchased_at = cursor.fetchone()

            cursor.execute(
                """
                UPDATE inventory
                SET stock = stock - %s
                WHERE product_id = %s
                """,
                (quantity, product_id),
            )

        conn.commit()
        return {
            "status": "success",
            "message": "Purchase completed.",
            "purchase_id": purchase_id,
            "product_id": product_id,
            "product_name": product[1],
            "quantity": quantity,
            "total": total,
            "stock_after": stock - quantity,
            "purchased_at": str(purchased_at),
        }
    except Exception:
        conn.rollback()
        return {
            "status": "error",
            "error_code": "BUY_EXECUTION_FAILED",
            "message": "Purchase failed safely and was rolled back.",
        }
    finally:
        conn.close()


def edit_product(
    product_id: int,
    field: Literal["name", "category", "price"],
    value: str,
) -> dict:
    """Edit one allowed product field: name, category, or price."""
    if product_id <= 0:
        return {
            "status": "error",
            "error_code": "INVALID_PRODUCT_ID",
            "message": "product_id must be a positive integer.",
        }

    if field not in {"name", "category", "price"}:
        return {
            "status": "error",
            "error_code": "FIELD_NOT_ALLOWED",
            "message": "Only name, category, or price may be edited.",
        }

    value = value.strip()
    if not value:
        return {
            "status": "error",
            "error_code": "EMPTY_VALUE",
            "message": "New value must not be empty.",
        }

    if field == "price":
        try:
            numeric_value = float(value)
        except ValueError:
            return {
                "status": "error",
                "error_code": "INVALID_PRICE",
                "message": "Price must be numeric.",
            }
        if numeric_value <= 0 or numeric_value > 10000:
            return {
                "status": "error",
                "error_code": "PRICE_OUT_OF_RANGE",
                "message": "Price must be greater than 0 and no more than 10000.",
            }

    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            product = _get_product_row(cursor, product_id)
            if product is None:
                conn.rollback()
                return {
                    "status": "error",
                    "error_code": "PRODUCT_NOT_FOUND",
                    "message": "Product not found.",
                }

            old_value = product[{"name": 1, "category": 2, "price": 3}[field]]
            new_value = numeric_value if field == "price" else value

            if not EXECUTE_WRITES:
                conn.rollback()
                return {
                    "status": "dry_run",
                    "message": "Edit validated but not executed. Set DEMO_EXECUTE_WRITES=true to enable writes.",
                    "product_id": product_id,
                    "field": field,
                    "old_value": float(old_value) if field == "price" else old_value,
                    "new_value": new_value,
                }

            # The column name is selected from a fixed allowlist above; the value is parameterized.
            cursor.execute(
                f"UPDATE products SET {field} = %s WHERE id = %s RETURNING id, name, category, price",
                (new_value, product_id),
            )
            updated = cursor.fetchone()

        conn.commit()
        return {
            "status": "success",
            "message": "Product updated.",
            "product": {
                "id": updated[0],
                "name": updated[1],
                "category": updated[2],
                "price": float(updated[3]),
            },
        }
    except Exception:
        conn.rollback()
        return {
            "status": "error",
            "error_code": "EDIT_EXECUTION_FAILED",
            "message": "Product edit failed safely and was rolled back.",
        }
    finally:
        conn.close()


def delete_product(product_id: int) -> dict:
    """Delete a product and its inventory row. Destructive; requires approval in the harness."""
    if product_id <= 0:
        return {
            "status": "error",
            "error_code": "INVALID_PRODUCT_ID",
            "message": "product_id must be a positive integer.",
        }

    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            product = _get_product_row(cursor, product_id)
            if product is None:
                conn.rollback()
                return {
                    "status": "error",
                    "error_code": "PRODUCT_NOT_FOUND",
                    "message": "Product not found.",
                }

            if not EXECUTE_WRITES:
                conn.rollback()
                return {
                    "status": "dry_run",
                    "message": "Delete validated but not executed. Set DEMO_EXECUTE_WRITES=true to enable writes.",
                    "product": {
                        "id": product[0],
                        "name": product[1],
                        "category": product[2],
                        "price": float(product[3]),
                    },
                }

            # Remove inventory first because inventory.product_id references products.id.
            cursor.execute("DELETE FROM inventory WHERE product_id = %s", (product_id,))
            cursor.execute(
                "DELETE FROM products WHERE id = %s RETURNING id, name, category, price",
                (product_id,),
            )
            deleted = cursor.fetchone()
            if deleted is None:
                conn.rollback()
                return {
                    "status": "error",
                    "error_code": "DELETE_NOT_COMPLETED",
                    "message": "Product could not be deleted.",
                }

        conn.commit()
        return {
            "status": "success",
            "message": "Product deleted.",
            "deleted_product": {
                "id": deleted[0],
                "name": deleted[1],
                "category": deleted[2],
                "price": float(deleted[3]),
            },
        }
    except Exception as exc:
        conn.rollback()
        # Avoid exposing SQL internals to the agent.
        return {
            "status": "error",
            "error_code": "DELETE_EXECUTION_FAILED",
            "message": "Delete failed safely. The database was rolled back.",
        }
    finally:
        conn.close()

