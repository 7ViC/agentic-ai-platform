"""
Tests for BigQueryStore, config, singletons, built-in tools, main app lifecycle.
"""

import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.testclient import TestClient

from app.config import Settings
from app.main import app
from app.models.database import BigQueryStore, get_store


# ── Config ─────────────────────────────────────────────────

def test_config_is_production():
    s = Settings(app_env="production")
    assert s.is_production is True
    assert Settings(app_env="development").is_production is False


def test_config_bq_full_dataset():
    s = Settings(gcp_project_id="my-proj", bq_dataset="my_ds")
    assert s.bq_full_dataset == "my-proj.my_ds"


# ── BigQueryStore In-Memory ────────────────────────────────

@pytest.mark.asyncio
async def test_store_insert_and_get():
    store = BigQueryStore()
    await store.init()
    row = await store.insert("tickets", {"title": "Test", "status": "open"})
    assert "id" in row
    assert "created_at" in row
    fetched = await store.get_by_id("tickets", row["id"])
    assert fetched["title"] == "Test"


@pytest.mark.asyncio
async def test_store_query_with_filters():
    store = BigQueryStore()
    await store.init()
    await store.insert("tickets", {"title": "A", "priority": "high"})
    await store.insert("tickets", {"title": "B", "priority": "low"})
    results = await store.query("tickets", filters={"priority": "high"})
    assert all(r["priority"] == "high" for r in results)


@pytest.mark.asyncio
async def test_store_query_order_and_pagination():
    store = BigQueryStore()
    await store.init()
    for i in range(5):
        await store.insert("tickets", {"title": f"T{i}"})
    page = await store.query("tickets", limit=2, offset=1)
    assert len(page) == 2


@pytest.mark.asyncio
async def test_store_update():
    store = BigQueryStore()
    await store.init()
    row = await store.insert("tickets", {"title": "Old", "status": "open"})
    updated = await store.update("tickets", row["id"], {"status": "closed"})
    assert updated["status"] == "closed"
    assert "updated_at" in updated


@pytest.mark.asyncio
async def test_store_update_not_found():
    store = BigQueryStore()
    await store.init()
    result = await store.update("tickets", "missing", {"title": "X"})
    assert result is None


@pytest.mark.asyncio
async def test_store_delete():
    store = BigQueryStore()
    await store.init()
    row = await store.insert("tickets", {"title": "Del"})
    assert await store.delete("tickets", row["id"]) is True
    assert await store.get_by_id("tickets", row["id"]) is None


@pytest.mark.asyncio
async def test_store_delete_not_found():
    store = BigQueryStore()
    await store.init()
    assert await store.delete("tickets", "missing") is False


@pytest.mark.asyncio
async def test_store_search():
    store = BigQueryStore()
    await store.init()
    await store.insert("knowledge_articles", {"title": "VPN Guide", "content": "How to VPN", "is_active": True})
    await store.insert("knowledge_articles", {"title": "DB Guide", "content": "SQL stuff", "is_active": True})
    results = await store.search("knowledge_articles", ["title", "content"], "VPN", {"is_active": True})
    assert len(results) >= 1
    assert any("VPN" in r["title"] for r in results)


@pytest.mark.asyncio
async def test_store_search_with_extra_filters():
    store = BigQueryStore()
    await store.init()
    await store.insert("knowledge_articles", {"title": "Net A", "content": "c", "category": "net", "is_active": True})
    await store.insert("knowledge_articles", {"title": "Net B", "content": "c", "category": "db", "is_active": True})
    results = await store.search("knowledge_articles", ["title"], "Net", {"category": "net", "is_active": True})
    assert all(r["category"] == "net" for r in results)


@pytest.mark.asyncio
async def test_store_search_no_match():
    store = BigQueryStore()
    await store.init()
    results = await store.search("knowledge_articles", ["title"], "nonexistent_xyz")
    assert results == []


@pytest.mark.asyncio
async def test_store_count():
    store = BigQueryStore()
    await store.init()
    await store.insert("tickets", {"title": "C1"})
    await store.insert("tickets", {"title": "C2"})
    assert await store.count("tickets") >= 2


@pytest.mark.asyncio
async def test_store_count_with_filters():
    store = BigQueryStore()
    await store.init()
    await store.insert("tickets", {"title": "X", "status": "open"})
    await store.insert("tickets", {"title": "Y", "status": "closed"})
    open_count = await store.count("tickets", {"status": "open"})
    assert open_count >= 1


@pytest.mark.asyncio
async def test_store_clear_all():
    store = BigQueryStore()
    await store.init()
    await store.insert("tickets", {"title": "Z"})
    store.clear_all()
    assert await store.count("tickets") == 0


@pytest.mark.asyncio
async def test_store_close():
    store = BigQueryStore()
    await store.init()
    await store.close()  # Should not raise


@pytest.mark.asyncio
async def test_store_init_without_gcp():
    store = BigQueryStore()
    await store.init()
    assert store._use_bigquery is False


def test_get_store_singleton():
    s1 = get_store()
    s2 = get_store()
    assert s1 is s2


# ── Entity Factories ──────────────────────────────────────

def test_entity_factories():
    from app.models.entities import new_ticket, new_approval, new_knowledge_article, new_agent_task

    t = new_ticket(title="T", description="D")
    assert t["title"] == "T"
    assert t["status"] == "open"

    a = new_approval(requester="u@c.com")
    assert a["status"] == "pending"

    k = new_knowledge_article(title="KB")
    assert k["is_active"] is True
    assert k["view_count"] == 0

    at = new_agent_task(agent_type="TicketAgent")
    assert at["status"] == "pending"


# ── Singleton Patterns ─────────────────────────────────────

def test_singletons():
    from app.core.llm import get_llm_client
    from app.core.memory import get_memory_store
    from app.core.tools import get_tool_executor, get_tool_registry

    assert get_tool_registry() is get_tool_registry()
    assert get_tool_executor() is get_tool_executor()
    assert get_llm_client() is get_llm_client()
    assert get_memory_store() is get_memory_store()
    assert get_store() is get_store()


# ── Built-in Tools ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_builtin_tools():
    from app.core.tools import (
        check_approval_policy, create_ticket, create_approval_request,
        create_knowledge_article, lookup_user,
        query_database, run_diagnostic, search_knowledge_base,
        search_tickets, send_notification,
    )

    r = await search_tickets(query="test")
    assert r["tool"] == "search_tickets"

    r = await create_ticket(title="Test ticket", description="Testing", priority="high")
    assert r["tool"] == "create_ticket"
    assert r["status"] == "open"

    r = await create_approval_request(title="SW License", description="$5k", requester="dev@co.com")
    assert r["tool"] == "create_approval_request"
    assert r["status"] == "pending"

    r = await create_knowledge_article(title="Guide", content="How to do things")
    assert r["tool"] == "create_knowledge_article"

    r = await query_database(sql_description="get users", database="analytics")
    assert r["database"] == "analytics"

    r = await send_notification(recipient="u@c.com", message="hi", channel="slack")
    assert r["status"] == "sent"

    r = await lookup_user(email="t@c.com")
    assert r["user"]["email"] == "t@c.com"

    r = await check_approval_policy(request_type="purchase", amount=500)
    assert r["auto_approve"] is True

    r = await check_approval_policy(request_type="purchase", amount=5000)
    assert r["auto_approve"] is False

    r = await search_knowledge_base(query="VPN")
    assert "results" in r

    r = await search_knowledge_base(query="VPN", category="networking")
    assert "results" in r

    r = await run_diagnostic(system="api", check_type="performance")
    assert r["status"] == "healthy"


@pytest.mark.asyncio
async def test_builtin_tools_registered():
    from app.core.tools import get_tool_registry
    registry = get_tool_registry()
    for name in ["search_tickets", "create_ticket", "query_database", "send_notification",
                  "lookup_user", "check_approval_policy", "search_knowledge_base",
                  "create_knowledge_article", "create_approval_request", "run_diagnostic"]:
        assert registry.get(name) is not None


# ── Main App ──────────────────────────────────────────────

def test_root_endpoint(sync_client):
    resp = sync_client.get("/")
    assert resp.status_code == 200
    assert resp.json()["llm"] == "Google Gemini"
    assert resp.json()["database"] == "BigQuery"


def test_health_endpoint(sync_client):
    resp = sync_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["llm_provider"] == "Google Gemini"
    assert data["llm_model"] == "gemini-2.0-flash"


def test_dashboard_endpoint(sync_client):
    resp = sync_client.get("/dashboard")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Agentic AI Platform" in resp.text


def test_global_exception_handler():
    from fastapi import APIRouter
    err_router = APIRouter()

    @err_router.get("/test-500-kaboom")
    async def explode():
        raise RuntimeError("Kaboom")

    app.include_router(err_router)

    with TestClient(app, raise_server_exceptions=False) as tc:
        resp = tc.get("/test-500-kaboom")
        assert resp.status_code == 500
        assert resp.json()["type"] == "RuntimeError"


# ── WebSocket ─────────────────────────────────────────────

def test_websocket_ping(sync_client):
    with sync_client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "ping"}))
        data = json.loads(ws.receive_text())
        assert data["type"] == "pong"


def test_websocket_subscribe(sync_client):
    with sync_client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "subscribe", "task_id": "t1"}))
        data = json.loads(ws.receive_text())
        assert data["type"] == "subscribed"


def test_websocket_task_specific(sync_client):
    with sync_client.websocket_connect("/ws/task/my-task") as ws:
        ws.send_text(json.dumps({"type": "ping"}))
        data = json.loads(ws.receive_text())
        assert data["type"] == "pong"


def test_websocket_invalid_json(sync_client):
    with sync_client.websocket_connect("/ws") as ws:
        ws.send_text("not json")
        ws.send_text(json.dumps({"type": "ping"}))
        data = json.loads(ws.receive_text())
        assert data["type"] == "pong"


# ── WebSocket Manager ────────────────────────────────────

def test_ws_manager_singleton():
    from app.api.websocket import get_ws_manager, manager
    assert get_ws_manager() is manager
