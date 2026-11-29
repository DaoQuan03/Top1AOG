"""
store_backend/ws_manager.py
[NGƯỜI B] Quản lý kết nối WebSocket theo session_id để đẩy sự kiện realtime
(UPDATE_CART, UPDATE_ORDER, SHOW_PRODUCTS, REQUIRE_PIN_CONFIRM) sang Frontend.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Set

from fastapi import WebSocket

from shared.schemas import WSEvent, WSEventType


class StoreWSManager:
    def __init__(self) -> None:
        self._connections: Dict[str, Set[WebSocket]] = defaultdict(set)

    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections[session_id].add(websocket)

    def disconnect(self, session_id: str, websocket: WebSocket) -> None:
        conns = self._connections.get(session_id)
        if conns and websocket in conns:
            conns.remove(websocket)
            if not conns:
                self._connections.pop(session_id, None)

    async def broadcast(self, session_id: str, event_type: WSEventType, payload: Dict[str, Any]) -> None:
        conns = list(self._connections.get(session_id, ()))
        if not conns:
            return
        event = WSEvent(event_type=event_type, session_id=session_id, payload=payload)
        message = event.model_dump_json()
        dead: list[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(session_id, ws)


ws_manager = StoreWSManager()
