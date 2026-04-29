"""
Direct service-layer tests using BigQueryStore in-memory mode.
"""

import pytest

from app.models.database import get_store
from app.services.approval_service import ApprovalService
from app.services.knowledge_service import KnowledgeService
from app.services.ticket_service import TicketService


# ── TicketService ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_ticket_create():
    svc = TicketService(get_store())
    t = await svc.create({"title": "T1", "description": "d", "priority": "high"})
    assert t["title"] == "T1"
    assert t["priority"] == "high"
    assert t["status"] == "open"

@pytest.mark.asyncio
async def test_ticket_get():
    svc = TicketService(get_store())
    t = await svc.create({"title": "G", "description": "d"})
    fetched = await svc.get(t["id"])
    assert fetched["id"] == t["id"]

@pytest.mark.asyncio
async def test_ticket_get_not_found():
    svc = TicketService(get_store())
    assert await svc.get("missing") is None

@pytest.mark.asyncio
async def test_ticket_list():
    svc = TicketService(get_store())
    await svc.create({"title": "L1", "description": "d"})
    await svc.create({"title": "L2", "description": "d"})
    results = await svc.list_all()
    assert len(results) >= 2

@pytest.mark.asyncio
async def test_ticket_list_filter():
    svc = TicketService(get_store())
    await svc.create({"title": "F", "description": "d", "priority": "critical"})
    results = await svc.list_all(priority="critical")
    assert all(r["priority"] == "critical" for r in results)

@pytest.mark.asyncio
async def test_ticket_update():
    svc = TicketService(get_store())
    t = await svc.create({"title": "U", "description": "d"})
    updated = await svc.update(t["id"], {"status": "resolved", "resolution": "Fixed"})
    assert updated["status"] == "resolved"

@pytest.mark.asyncio
async def test_ticket_update_not_found():
    svc = TicketService(get_store())
    assert await svc.update("missing", {"title": "X"}) is None

@pytest.mark.asyncio
async def test_ticket_delete():
    svc = TicketService(get_store())
    t = await svc.create({"title": "D", "description": "d"})
    assert await svc.delete(t["id"]) is True
    assert await svc.get(t["id"]) is None

@pytest.mark.asyncio
async def test_ticket_delete_not_found():
    svc = TicketService(get_store())
    assert await svc.delete("missing") is False

@pytest.mark.asyncio
async def test_ticket_count():
    svc = TicketService(get_store())
    await svc.create({"title": "C1", "description": "d"})
    await svc.create({"title": "C2", "description": "d"})
    assert await svc.count() >= 2

# ── ApprovalService ────────────────────────────────────────

@pytest.mark.asyncio
async def test_approval_create():
    svc = ApprovalService(get_store())
    a = await svc.create({"request_type": "purchase", "title": "SW", "requester": "u@c.com"})
    assert a["status"] == "pending"

@pytest.mark.asyncio
async def test_approval_get():
    svc = ApprovalService(get_store())
    a = await svc.create({"request_type": "t", "title": "A", "requester": "u@c.com"})
    assert (await svc.get(a["id"]))["id"] == a["id"]

@pytest.mark.asyncio
async def test_approval_get_not_found():
    svc = ApprovalService(get_store())
    assert await svc.get("missing") is None

@pytest.mark.asyncio
async def test_approval_list_pending():
    svc = ApprovalService(get_store())
    await svc.create({"request_type": "t", "title": "P", "requester": "u@c.com", "approver": "boss@c.com"})
    results = await svc.list_pending()
    assert len(results) >= 1
    filtered = await svc.list_pending(approver="boss@c.com")
    assert all(r["approver"] == "boss@c.com" for r in filtered)

@pytest.mark.asyncio
async def test_approval_decide():
    svc = ApprovalService(get_store())
    a = await svc.create({"request_type": "t", "title": "D", "requester": "u@c.com"})
    decided = await svc.decide(a["id"], {"status": "approved", "approver": "b@c.com", "decision_reason": "OK"})
    assert decided["status"] == "approved"

@pytest.mark.asyncio
async def test_approval_decide_not_found():
    svc = ApprovalService(get_store())
    assert await svc.decide("missing", {"status": "approved", "approver": "x"}) is None

# ── KnowledgeService ───────────────────────────────────────

@pytest.mark.asyncio
async def test_knowledge_create():
    svc = KnowledgeService(get_store())
    a = await svc.create({"title": "KB1", "content": "stuff", "tags": ["t1"]})
    assert a["title"] == "KB1"
    assert a["is_active"] is True

@pytest.mark.asyncio
async def test_knowledge_get():
    svc = KnowledgeService(get_store())
    a = await svc.create({"title": "G", "content": "c"})
    fetched = await svc.get(a["id"])
    assert fetched["view_count"] >= 1

@pytest.mark.asyncio
async def test_knowledge_get_not_found():
    svc = KnowledgeService(get_store())
    assert await svc.get("missing") is None

@pytest.mark.asyncio
async def test_knowledge_search():
    svc = KnowledgeService(get_store())
    await svc.create({"title": "VPN Troubleshooting", "content": "How to fix VPN"})
    results = await svc.search("VPN")
    assert len(results) >= 1

@pytest.mark.asyncio
async def test_knowledge_search_empty():
    svc = KnowledgeService(get_store())
    assert await svc.search("nonexistent_xyz_123") == []

@pytest.mark.asyncio
async def test_knowledge_list():
    svc = KnowledgeService(get_store())
    await svc.create({"title": "L1", "content": "c1"})
    results = await svc.list_all()
    assert len(results) >= 1

@pytest.mark.asyncio
async def test_knowledge_delete():
    svc = KnowledgeService(get_store())
    a = await svc.create({"title": "Del", "content": "c"})
    assert await svc.delete(a["id"]) is True

@pytest.mark.asyncio
async def test_knowledge_delete_not_found():
    svc = KnowledgeService(get_store())
    assert await svc.delete("missing") is False
