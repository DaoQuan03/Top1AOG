"""
store_backend/main.py
[NGƯỜI B] FastAPI Server cho Mock Store:
- 6 Tool Endpoints chuẩn shared/endpoints.py + 1 Secure Handoff PIN Endpoint
- WebSocket /ws/store/{session_id} phát sự kiện realtime sang Frontend
- CORS mở sẵn cho localhost:3000 / localhost:5173
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from store_backend.database import db_session, init_db
from store_backend.routers import cart, orders, products
from store_backend.search_engine import ensure_fts_index
from store_backend.ws_manager import ws_manager


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    init_db()
    with db_session() as conn:
        ensure_fts_index(conn)
        orders.ensure_checkout_sessions_table(conn)
    yield


app = FastAPI(
    title="Voice Shopping Agent — Mock Store Backend",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(products.router)
app.include_router(cart.router)
app.include_router(orders.router)


@app.get("/health")
def health_check() -> dict:
    with db_session() as conn:
        prod_count = conn.execute("SELECT COUNT(*) FROM products;").fetchone()[0]
        voucher_count = conn.execute("SELECT COUNT(*) FROM vouchers;").fetchone()[0]
    return {
        "status": "ok",
        "products": prod_count,
        "vouchers": voucher_count,
    }


@app.websocket("/ws/store/{session_id}")
async def store_websocket(websocket: WebSocket, session_id: str) -> None:
    await ws_manager.connect(session_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(session_id, websocket)
