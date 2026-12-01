"""
store_backend/database.py
[NGƯỜI B] Kết nối SQLite (mặc định) / PostgreSQL theo biến môi trường DATABASE_URL
và khởi tạo schema khớp 100% với shared/schemas.py.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Iterator
from contextlib import contextmanager


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "store_backend" / "mock_store.db"


def _load_env_file() -> None:
    """Nạp đơn giản file .env ở thư mục gốc nếu tồn tại (không phụ thuộc python-dotenv)."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_database_url() -> str:
    _load_env_file()
    return os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")


def resolve_sqlite_path(database_url: str | None = None) -> Path:
    url = database_url or get_database_url()
    if not url.startswith("sqlite:///"):
        raise ValueError(
            f"DATABASE_URL hiện tại ('{url}') không phải SQLite. "
            "Hãy cài psycopg2/SQLAlchemy nếu chuyển sang PostgreSQL."
        )
    raw_path = url[len("sqlite:///"):]
    path = Path(raw_path)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_connection(database_url: str | None = None) -> sqlite3.Connection:
    db_path = resolve_sqlite_path(database_url)
    conn = sqlite3.connect(str(db_path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 15000;")
    return conn


@contextmanager
def db_session(database_url: str | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(database_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(database_url: str | None = None) -> Path:
    """Khởi tạo toàn bộ bảng cho Mock Store (products, reviews, vouchers, cart, orders)."""
    db_path = resolve_sqlite_path(database_url)
    with db_session(database_url) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                brand TEXT NOT NULL,
                category TEXT NOT NULL,
                price INTEGER NOT NULL CHECK(price > 0),
                original_price INTEGER,
                rating REAL NOT NULL CHECK(rating >= 0.0 AND rating <= 5.0),
                sold_count INTEGER NOT NULL DEFAULT 0,
                is_mall INTEGER NOT NULL DEFAULT 0,
                location TEXT NOT NULL,
                thumbnail_url TEXT NOT NULL,
                variants TEXT NOT NULL DEFAULT '{}',
                applicable_vouchers TEXT NOT NULL DEFAULT '[]',
                description TEXT,
                stock INTEGER NOT NULL DEFAULT 100
            );

            CREATE TABLE IF NOT EXISTS reviews (
                review_id TEXT PRIMARY KEY,
                product_id TEXT NOT NULL,
                author TEXT NOT NULL,
                rating REAL NOT NULL CHECK(rating >= 1.0 AND rating <= 5.0),
                comment TEXT NOT NULL,
                sentiment TEXT NOT NULL CHECK(sentiment IN ('positive', 'neutral', 'negative')),
                created_at TEXT,
                FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS vouchers (
                code TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                discount_type TEXT NOT NULL CHECK(discount_type IN ('fixed', 'percent', 'freeship')),
                discount_value INTEGER NOT NULL CHECK(discount_value > 0),
                min_order_value INTEGER NOT NULL DEFAULT 0,
                max_discount INTEGER
            );

            CREATE TABLE IF NOT EXISTS cart_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                quantity INTEGER NOT NULL DEFAULT 1 CHECK(quantity >= 1),
                selected_variants TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS session_vouchers (
                session_id TEXT NOT NULL,
                voucher_code TEXT NOT NULL,
                PRIMARY KEY (session_id, voucher_code),
                FOREIGN KEY (voucher_code) REFERENCES vouchers(code) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                checkout_session_id TEXT,
                items_json TEXT NOT NULL,
                subtotal INTEGER NOT NULL,
                discount_amount INTEGER NOT NULL DEFAULT 0,
                shipping_fee INTEGER NOT NULL DEFAULT 0,
                final_total INTEGER NOT NULL,
                payment_method TEXT NOT NULL CHECK(payment_method IN ('COD', 'ShopeePay', 'Card')),
                shipping_address TEXT NOT NULL,
                shipping_method TEXT NOT NULL CHECK(shipping_method IN ('Hỏa tốc', 'Nhanh', 'Tiết kiệm')),
                status TEXT NOT NULL,
                cancel_reason TEXT,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
            CREATE INDEX IF NOT EXISTS idx_products_brand ON products(brand);
            CREATE INDEX IF NOT EXISTS idx_products_price ON products(price);
            CREATE INDEX IF NOT EXISTS idx_reviews_product ON reviews(product_id);
            CREATE INDEX IF NOT EXISTS idx_cart_session ON cart_items(session_id);
            CREATE INDEX IF NOT EXISTS idx_orders_session ON orders(session_id);
            """
        )
    return db_path
