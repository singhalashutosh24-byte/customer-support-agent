"""Step 1: a mock store database."""
import sqlite3
from datetime import date, timedelta


def create_db(path=":memory:"):
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.executescript("""
        DROP TABLE IF EXISTS orders;
        CREATE TABLE orders (
            id          TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            item        TEXT NOT NULL,
            amount      INTEGER NOT NULL,
            order_date  TEXT NOT NULL,
            refunded    INTEGER NOT NULL DEFAULT 0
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
    row = db.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    return dict(row) if row else None


if __name__ == "__main__":
    db = create_db()
    for oid in ["A1", "A2", "A3", "A4", "A5", "Z9"]:
        print(oid, get_order(db, oid))
