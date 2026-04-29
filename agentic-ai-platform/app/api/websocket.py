"""
WebSocket endpoint for real-time agent execution updates.
Clients connect and receive live events as agents process tasks.
"""

import asyncio
import json
from datetime import datetime, timezone
from typing import Dict, Set

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["WebSocket"])


class ConnectionManager:
    """Manages active WebSocket connections grouped by task_id."""

    def __init__(self):
        # task_id -> set of connected websockets
        self._connections: Dict[str, Set[WebSocket]] = {}
        # broadcast to all connections
        self._global_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket, task_id: str = "global"):
        await websocket.accept()
        if task_id == "global":
            self._global_connections.add(websocket)
        else:
            if task_id not in self._connections:
                self._connections[task_id] = set()
            self._connections[task_id].add(websocket)

        logger.info("ws_connected", task_id=task_id, total=self.total_connections)

    def disconnect(self, websocket: WebSocket, task_id: str = "global"):
        if task_id == "global":
            self._global_connections.discard(websocket)
        elif task_id in self._connections:
            self._connections[task_id].discard(websocket)
            if not self._connections[task_id]:
                del self._connections[task_id]

        logger.info("ws_disconnected", task_id=task_id)

    async def send_event(self, task_id: str, event: str, data: dict):
        """Send an event to all connections watching a specific task + global."""
        message = json.dumps({
            "event": event,
            "task_id": task_id,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # Send to task-specific watchers
        targets = set()
        if task_id in self._connections:
            targets.update(self._connections[task_id])
        targets.update(self._global_connections)

        disconnected = set()
        for ws in targets:
            try:
                await ws.send_text(message)
            except Exception:
                disconnected.add(ws)

        # Clean up disconnected
        for ws in disconnected:
            self.disconnect(ws, task_id)

    async def broadcast(self, event: str, data: dict):
        """Broadcast an event to all global connections."""
        message = json.dumps({
            "event": event,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        disconnected = set()
        for ws in self._global_connections:
            try:
                await ws.send_text(message)
            except Exception:
                disconnected.add(ws)

        for ws in disconnected:
            self._global_connections.discard(ws)

    @property
    def total_connections(self) -> int:
        task_conns = sum(len(s) for s in self._connections.values())
        return task_conns + len(self._global_connections)


# Global connection manager singleton
manager = ConnectionManager()


def get_ws_manager() -> ConnectionManager:
    return manager


@router.websocket("/ws")
async def websocket_global(websocket: WebSocket):
    """Connect to receive all platform events."""
    await manager.connect(websocket, "global")
    try:
        while True:
            # Keep connection alive; receive pings or commands
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                if msg.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                elif msg.get("type") == "subscribe" and msg.get("task_id"):
                    # Subscribe to a specific task
                    task_id = msg["task_id"]
                    if task_id not in manager._connections:
                        manager._connections[task_id] = set()
                    manager._connections[task_id].add(websocket)
                    await websocket.send_text(json.dumps({
                        "type": "subscribed",
                        "task_id": task_id,
                    }))
            except json.JSONDecodeError:
                pass
    except WebSocketDisconnect:
        manager.disconnect(websocket, "global")


@router.websocket("/ws/task/{task_id}")
async def websocket_task(websocket: WebSocket, task_id: str):
    """Connect to receive events for a specific task."""
    await manager.connect(websocket, task_id)
    try:
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                if msg.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except json.JSONDecodeError:
                pass
    except WebSocketDisconnect:
        manager.disconnect(websocket, task_id)
