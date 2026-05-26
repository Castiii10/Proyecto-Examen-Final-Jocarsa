from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Customer:
    id: str
    name: str
    email: str
    segment: str


@dataclass(frozen=True)
class Invoice:
    id: str
    customer_id: str
    issued_on: str
    due_on: str
    status: str
    amount_eur: float


def seed_data() -> tuple[list[Customer], list[Invoice]]:
    customers = [
        Customer(id="C001", name="Panadería Sol", email="sol@panaderia.test", segment="retail"),
        Customer(id="C002", name="Taller Norte", email="info@tallernorte.test", segment="b2b"),
        Customer(id="C003", name="Clínica Río", email="admin@clinicario.test", segment="b2b"),
    ]
    invoices = [
        Invoice(id="F1001", customer_id="C001", issued_on="2026-04-01", due_on="2026-04-30", status="paid", amount_eur=189.50),
        Invoice(id="F1002", customer_id="C002", issued_on="2026-03-15", due_on="2026-04-15", status="overdue", amount_eur=1240.00),
        Invoice(id="F1003", customer_id="C002", issued_on="2026-05-05", due_on="2026-06-04", status="open", amount_eur=310.00),
        Invoice(id="F1004", customer_id="C003", issued_on="2026-02-10", due_on="2026-03-10", status="overdue", amount_eur=5200.00),
    ]
    return customers, invoices


def list_customers(customers: list[Customer]) -> list[dict]:
    return [c.__dict__ for c in customers]


def list_invoices(invoices: list[Invoice], status: str | None = None, customer_id: str | None = None) -> list[dict]:
    out = invoices
    if status:
        out = [i for i in out if i.status == status]
    if customer_id:
        out = [i for i in out if i.customer_id == customer_id]
    return [i.__dict__ for i in out]


def invoice_total(invoices: list[Invoice], customer_id: str) -> float:
    return float(sum(i.amount_eur for i in invoices if i.customer_id == customer_id))


def overdue_summary(customers: list[Customer], invoices: list[Invoice]) -> list[dict]:
    cust_by_id = {c.id: c for c in customers}
    overdue = [i for i in invoices if i.status == "overdue"]
    by_customer: dict[str, float] = {}
    for inv in overdue:
        by_customer[inv.customer_id] = by_customer.get(inv.customer_id, 0.0) + float(inv.amount_eur)
    rows: list[dict] = []
    for cid, amount in sorted(by_customer.items(), key=lambda x: -x[1]):
        c = cust_by_id.get(cid)
        rows.append({"customer_id": cid, "customer_name": c.name if c else cid, "overdue_eur": amount})
    return rows


def today_iso() -> str:
    return date.today().isoformat()
