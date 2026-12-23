
import sqlite3

DB_NAME = "database/fraud_detection.db"


def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


def create_table():
    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            step INTEGER,
            amount REAL,
            transaction_type TEXT,
            fraud_score REAL,
            prediction TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def save_transaction(step, amount, transaction_type, fraud_score, prediction):
    conn = get_connection()

    conn.execute("""
        INSERT INTO transactions
        (step, amount, transaction_type, fraud_score, prediction)
        VALUES (?, ?, ?, ?, ?)
    """, (step, amount, transaction_type, fraud_score, prediction))

    conn.commit()
    conn.close()

def get_transactions():
    conn = get_connection()

    transactions = conn.execute("""
        SELECT * FROM transactions
        ORDER BY created_at DESC
    """).fetchall()

    conn.close()

    return transactions

if __name__ == "__main__":
    create_table()
    print("Database and transactions table created successfully!")