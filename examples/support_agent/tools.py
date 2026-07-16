"""Custom tools for the support agent.

This is the pattern for real integrations: define a function, decorate it
with @tool, list its name in agent.yaml. In production this would call your
OMS/CRM API instead of the in-memory table.
"""

from __future__ import annotations

import json

from agentic.tools import tool

_ORDERS = {
    "ORD-1001": {"status": "shipped", "carrier": "DHL", "eta": "2026-07-18", "items": ["Cloud Router X2"]},
    "ORD-1002": {"status": "processing", "carrier": None, "eta": "2026-07-22", "items": ["Edge Gateway"]},
    "ORD-1003": {"status": "delivered", "carrier": "Aramex", "eta": "2026-07-10", "items": ["Rack Kit"]},
}


@tool(
    "lookup_order",
    "Look up a customer order by its ID (format ORD-XXXX). Returns status, carrier, ETA and items.",
    {
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "Order ID, e.g. ORD-1001"}},
        "required": ["order_id"],
    },
)
async def lookup_order(order_id: str) -> str:
    order = _ORDERS.get(order_id.strip().upper())
    if order is None:
        return f"No order found with ID {order_id}."
    return json.dumps({"order_id": order_id.upper(), **order})


KNOWLEDGE_BASE = [
    {
        "id": "policy-refunds",
        "text": "Refund policy: full refund within 30 days of delivery for unused hardware. "
        "Software subscriptions are refundable pro-rata within 14 days of activation.",
        "metadata": {"category": "policy"},
    },
    {
        "id": "policy-shipping",
        "text": "Shipping: orders ship within 2 business days. GCC deliveries take 2-4 days "
        "(DHL/Aramex); international 5-10 days. Tracking is emailed at dispatch.",
        "metadata": {"category": "policy"},
    },
    {
        "id": "policy-support",
        "text": "Support hours: Sunday-Thursday 08:00-20:00 GST. Enterprise SLA customers get "
        "24/7 coverage with a 1-hour response target for P1 incidents.",
        "metadata": {"category": "policy"},
    },
]
