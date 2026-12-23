"""Mock store database (SQLite) and refund records."""
import sqlite3
from datetime import date, datetime, timedelta


def create_db(path=":memory:"):
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript("""
        DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS refunds;
        CREATE TABLE orders (
            id          TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            item        TEXT NOT NULL,
            amount      INTEGER NOT NULL,
            order_date  TEXT NOT NULL,
            refunded    INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE refunds (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id    TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            amount      INTEGER NOT NULL,
            late        INTEGER NOT NULL,
            status      TEXT NOT NULL,   -- paid_auto, paid_human, pending, rejected
            reason      TEXT NOT NULL,
            created_at  TEXT NOT NULL
        );
    """)
    today = date.today()
    rows = [  # id, customer, item, amount (Rs), age in days, refunded
        ("A1", "riya", "Kettle", 500, 3, 0),
        ("A2", "aman", "Headphones", 5000, 5, 0),
        ("A3", "riya", "Mixer", 800, 45, 0),
        ("A4", "riya", "Lamp", 400, 40, 0),
        ("A5", "riya", "Toaster", 1200, 10, 1),
    ]
    db.executemany(
        "INSERT INTO orders VALUES (?,?,?,?,?,?)",
        [(i, c, item, amt, (today - timedelta(days=age)).isoformat(), r)
         for i, c, item, amt, age, r in rows],
    )
    db.commit()
    return db


def get_order(db, order_id):
    order_id = order_id.strip().upper()
    row = db.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    return dict(row) if row else None


def record_refund(db, order, status, late, reason):
    """Write one refund record. If the refund is paid, mark the order as refunded."""
    db.execute(
        "INSERT INTO refunds (order_id, customer_id, amount, late, status, reason, created_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (order["id"], order["customer_id"], order["amount"], int(late), status, reason,
         datetime.now().isoformat(timespec="seconds")),
    )
    if status.startswith("paid"):
        db.execute("UPDATE orders SET refunded = 1 WHERE id = ?", (order["id"],))
    db.commit()


def late_auto_used(db, customer_id):
    """Has this customer already had a late claim auto-approved?"""
    row = db.execute(
        "SELECT 1 FROM refunds WHERE customer_id = ? AND late = 1 AND status = 'paid_auto' LIMIT 1",
        (customer_id,),
    ).fetchone()
    return row is not None


if __name__ == "__main__":
    db = create_db()
    for oid in ["A1", "A2", "A3", "A4", "A5", "Z9"]:
        print(oid, get_order(db, oid))