"""
API endpoint tests — tickets, approvals, knowledge, tasks, health.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient


# ── Health ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_root(client: AsyncClient):
    resp = await client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "operational"
    assert data["llm"] == "Google Gemini"
    assert data["database"] == "BigQuery"


@pytest.mark.asyncio
async def test_health(client: AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["llm_provider"] == "Google Gemini"
    assert data["agents_available"] == 4


@pytest.mark.asyncio
async def test_list_tools(client: AsyncClient):
    resp = await client.get("/api/v1/tools")
    assert resp.status_code == 200
    assert resp.json()["total"] > 0


# ── Tickets ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_ticket(client: AsyncClient):
    resp = await client.post("/api/v1/tickets", json={
        "title": "Server down", "description": "Production API 504", "priority": "critical",
    })
    assert resp.status_code == 201
    data = resp.json()
    assert data["title"] == "Server down"
    assert data["status"] == "open"
    assert data["priority"] == "critical"
    assert "id" in data


@pytest.mark.asyncio
async def test_get_ticket(client: AsyncClient):
    cr = await client.post("/api/v1/tickets", json={"title": "Get test", "description": "d"})
    tid = cr.json()["id"]
    resp = await client.get(f"/api/v1/tickets/{tid}")
    assert resp.status_code == 200
    assert resp.json()["id"] == tid


@pytest.mark.asyncio
async def test_get_ticket_not_found(client: AsyncClient):
    resp = await client.get("/api/v1/tickets/missing-xyz")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_list_tickets(client: AsyncClient):
    await client.post("/api/v1/tickets", json={"title": "A", "description": "d"})
    resp = await client.get("/api/v1/tickets")
    assert resp.status_code == 200
    assert len(resp.json()) >= 1


@pytest.mark.asyncio
async def test_list_tickets_filter(client: AsyncClient):
    await client.post("/api/v1/tickets", json={"title": "C", "description": "d", "priority": "critical"})
    resp = await client.get("/api/v1/tickets?priority=critical")
    assert resp.status_code == 200
    assert all(t["priority"] == "critical" for t in resp.json())


@pytest.mark.asyncio
async def test_update_ticket(client: AsyncClient):
    cr = await client.post("/api/v1/tickets", json={"title": "Upd", "description": "d"})
    tid = cr.json()["id"]
    resp = await client.patch(f"/api/v1/tickets/{tid}", json={"status": "in_progress"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "in_progress"


@pytest.mark.asyncio
async def test_update_ticket_not_found(client: AsyncClient):
    resp = await client.patch("/api/v1/tickets/missing", json={"title": "X"})
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_delete_ticket(client: AsyncClient):
    cr = await client.post("/api/v1/tickets", json={"title": "Del", "description": "d"})
    tid = cr.json()["id"]
    resp = await client.delete(f"/api/v1/tickets/{tid}")
    assert resp.status_code == 204
    assert (await client.get(f"/api/v1/tickets/{tid}")).status_code == 404


@pytest.mark.asyncio
async def test_delete_ticket_not_found(client: AsyncClient):
    resp = await client.delete("/api/v1/tickets/missing")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_resolve_ticket_not_found(client: AsyncClient):
    resp = await client.post("/api/v1/tickets/missing/resolve")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_resolve_ticket(client: AsyncClient):
    cr = await client.post("/api/v1/tickets", json={"title": "Fix", "description": "bug", "priority": "high"})
    tid = cr.json()["id"]
    with patch("app.api.routes.tickets.get_orchestrator") as m:
        m.return_value.process = AsyncMock(return_value={"status": "completed"})
        resp = await client.post(f"/api/v1/tickets/{tid}/resolve")
        assert resp.status_code == 200


# ── Approvals ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_approval(client: AsyncClient):
    resp = await client.post("/api/v1/approvals", json={
        "request_type": "purchase", "title": "Datadog", "requester": "dev@co.com",
    })
    assert resp.status_code == 201
    assert resp.json()["status"] == "pending"


@pytest.mark.asyncio
async def test_get_approval(client: AsyncClient):
    cr = await client.post("/api/v1/approvals", json={
        "request_type": "t", "title": "A", "requester": "u@c.com",
    })
    aid = cr.json()["id"]
    resp = await client.get(f"/api/v1/approvals/{aid}")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_get_approval_not_found(client: AsyncClient):
    assert (await client.get("/api/v1/approvals/missing")).status_code == 404


@pytest.mark.asyncio
async def test_list_pending_approvals(client: AsyncClient):
    await client.post("/api/v1/approvals", json={
        "request_type": "t", "title": "P", "requester": "u@c.com",
    })
    resp = await client.get("/api/v1/approvals/pending")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_decide_approval(client: AsyncClient):
    cr = await client.post("/api/v1/approvals", json={
        "request_type": "budget", "title": "Q3", "requester": "f@c.com",
    })
    aid = cr.json()["id"]
    resp = await client.post(f"/api/v1/approvals/{aid}/decide", json={
        "status": "approved", "decision_reason": "OK", "approver": "cfo@c.com",
    })
    assert resp.status_code == 200
    assert resp.json()["status"] == "approved"


@pytest.mark.asyncio
async def test_decide_approval_not_found(client: AsyncClient):
    resp = await client.post("/api/v1/approvals/missing/decide", json={
        "status": "approved", "approver": "x@c.com",
    })
    assert resp.status_code == 404


# ── Knowledge ──────────────────────────────────────────────

@pytest.mark.asyncio
async def test_create_article(client: AsyncClient):
    resp = await client.post("/api/v1/knowledge", json={
        "title": "VPN Guide", "content": "How to setup VPN", "tags": ["vpn"],
    })
    assert resp.status_code == 201
    assert resp.json()["title"] == "VPN Guide"


@pytest.mark.asyncio
async def test_get_article(client: AsyncClient):
    cr = await client.post("/api/v1/knowledge", json={"title": "KB", "content": "c"})
    aid = cr.json()["id"]
    resp = await client.get(f"/api/v1/knowledge/{aid}")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_get_article_not_found(client: AsyncClient):
    assert (await client.get("/api/v1/knowledge/missing")).status_code == 404


@pytest.mark.asyncio
async def test_list_articles(client: AsyncClient):
    await client.post("/api/v1/knowledge", json={"title": "A1", "content": "c1"})
    resp = await client.get("/api/v1/knowledge")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_search_knowledge(client: AsyncClient):
    await client.post("/api/v1/knowledge", json={
        "title": "Docker Guide", "content": "docker run", "category": "devops",
    })
    resp = await client.post("/api/v1/knowledge/search", json={"query": "Docker", "top_k": 5})
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_ai_search(client: AsyncClient):
    with patch("app.api.routes.knowledge.get_orchestrator") as m:
        m.return_value.process = AsyncMock(return_value={"status": "completed"})
        resp = await client.post("/api/v1/knowledge/ai-search", json={"query": "VPN"})
        assert resp.status_code == 200


@pytest.mark.asyncio
async def test_delete_article(client: AsyncClient):
    cr = await client.post("/api/v1/knowledge", json={"title": "Del", "content": "c"})
    aid = cr.json()["id"]
    resp = await client.delete(f"/api/v1/knowledge/{aid}")
    assert resp.status_code == 204


@pytest.mark.asyncio
async def test_delete_article_not_found(client: AsyncClient):
    assert (await client.delete("/api/v1/knowledge/missing")).status_code == 404


# ── Tasks ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_list_agents(client: AsyncClient):
    resp = await client.get("/api/v1/tasks/agents")
    assert resp.status_code == 200
    assert len(resp.json()) == 4


@pytest.mark.asyncio
async def test_submit_sync_task(client: AsyncClient):
    with patch("app.api.routes.tasks.get_orchestrator") as m:
        m.return_value.process = AsyncMock(return_value={"status": "completed"})
        resp = await client.post("/api/v1/tasks/sync", json={"instruction": "test"})
        assert resp.status_code == 200


@pytest.mark.asyncio
async def test_submit_async_task(client: AsyncClient):
    with patch("app.api.routes.tasks.get_orchestrator") as m:
        m.return_value.process = AsyncMock(return_value={"status": "completed"})
        resp = await client.post("/api/v1/tasks", json={"instruction": "test"})
        assert resp.status_code == 202
        assert "task_id" in resp.json()


@pytest.mark.asyncio
async def test_task_status_not_found(client: AsyncClient):
    assert (await client.get("/api/v1/tasks/missing/status")).status_code == 404


@pytest.mark.asyncio
async def test_task_result_not_found(client: AsyncClient):
    assert (await client.get("/api/v1/tasks/missing/result")).status_code == 404


@pytest.mark.asyncio
async def test_memory_stats(client: AsyncClient):
    resp = await client.get("/api/v1/tasks/memory/stats")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_task_memory(client: AsyncClient):
    resp = await client.get("/api/v1/tasks/memory/some-task")
    assert resp.status_code == 200
