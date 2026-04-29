"""
Tests for the WebSocket ConnectionManager.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.api.websocket import ConnectionManager


@pytest.mark.asyncio
async def test_ws_manager_connect():
    manager = ConnectionManager()
    ws = AsyncMock()

    await manager.connect(ws, "global")
    assert manager.total_connections == 1
    ws.accept.assert_called_once()


@pytest.mark.asyncio
async def test_ws_manager_connect_to_task():
    manager = ConnectionManager()
    ws = AsyncMock()

    await manager.connect(ws, "task-123")
    assert manager.total_connections == 1
    assert "task-123" in manager._connections


@pytest.mark.asyncio
async def test_ws_manager_disconnect_global():
    manager = ConnectionManager()
    ws = AsyncMock()

    await manager.connect(ws, "global")
    assert manager.total_connections == 1

    manager.disconnect(ws, "global")
    assert manager.total_connections == 0


@pytest.mark.asyncio
async def test_ws_manager_disconnect_task():
    manager = ConnectionManager()
    ws = AsyncMock()

    await manager.connect(ws, "task-1")
    manager.disconnect(ws, "task-1")
    assert manager.total_connections == 0
    assert "task-1" not in manager._connections


@pytest.mark.asyncio
async def test_ws_manager_disconnect_cleans_empty_task():
    manager = ConnectionManager()
    ws1 = AsyncMock()
    ws2 = AsyncMock()

    await manager.connect(ws1, "task-1")
    await manager.connect(ws2, "task-1")
    assert manager.total_connections == 2

    manager.disconnect(ws1, "task-1")
    assert "task-1" in manager._connections  # ws2 still there

    manager.disconnect(ws2, "task-1")
    assert "task-1" not in manager._connections  # cleaned up


@pytest.mark.asyncio
async def test_ws_manager_send_event_to_task():
    manager = ConnectionManager()
    ws = AsyncMock()

    await manager.connect(ws, "task-42")
    await manager.send_event("task-42", "agent_started", {"agent": "TicketAgent"})

    ws.send_text.assert_called_once()
    sent_data = json.loads(ws.send_text.call_args[0][0])
    assert sent_data["event"] == "agent_started"
    assert sent_data["task_id"] == "task-42"
    assert sent_data["data"]["agent"] == "TicketAgent"


@pytest.mark.asyncio
async def test_ws_manager_send_event_to_global():
    manager = ConnectionManager()
    ws_global = AsyncMock()

    await manager.connect(ws_global, "global")
    await manager.send_event("task-99", "task_complete", {"status": "done"})

    # Global watchers should receive all events
    ws_global.send_text.assert_called_once()
    sent_data = json.loads(ws_global.send_text.call_args[0][0])
    assert sent_data["event"] == "task_complete"


@pytest.mark.asyncio
async def test_ws_manager_send_event_cleans_disconnected():
    manager = ConnectionManager()
    ws_good = AsyncMock()
    ws_bad = AsyncMock()
    ws_bad.send_text = AsyncMock(side_effect=Exception("Connection lost"))

    await manager.connect(ws_good, "task-1")
    await manager.connect(ws_bad, "task-1")
    assert manager.total_connections == 2

    await manager.send_event("task-1", "update", {"info": "test"})

    # Good one should have received, bad one should be removed
    ws_good.send_text.assert_called_once()
    assert manager.total_connections == 1


@pytest.mark.asyncio
async def test_ws_manager_broadcast():
    manager = ConnectionManager()
    ws1 = AsyncMock()
    ws2 = AsyncMock()

    await manager.connect(ws1, "global")
    await manager.connect(ws2, "global")

    await manager.broadcast("system_alert", {"message": "maintenance"})

    assert ws1.send_text.call_count == 1
    assert ws2.send_text.call_count == 1


@pytest.mark.asyncio
async def test_ws_manager_broadcast_cleans_disconnected():
    manager = ConnectionManager()
    ws_good = AsyncMock()
    ws_bad = AsyncMock()
    ws_bad.send_text = AsyncMock(side_effect=Exception("Dead"))

    await manager.connect(ws_good, "global")
    await manager.connect(ws_bad, "global")

    await manager.broadcast("ping", {})

    assert len(manager._global_connections) == 1


@pytest.mark.asyncio
async def test_ws_manager_total_connections():
    manager = ConnectionManager()

    ws1 = AsyncMock()
    ws2 = AsyncMock()
    ws3 = AsyncMock()

    await manager.connect(ws1, "global")
    await manager.connect(ws2, "task-a")
    await manager.connect(ws3, "task-b")

    assert manager.total_connections == 3

    manager.disconnect(ws2, "task-a")
    assert manager.total_connections == 2
