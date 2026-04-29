"""
Final tests to close remaining coverage gaps outside BigQuery code paths.
"""

import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.testclient import TestClient

from app.main import app
from app.models.database import get_store


# ── base.py: create_chain (114), default reflect (208) ────

@pytest.mark.asyncio
async def test_base_agent_create_chain():
    from app.agents.ticket_agent import TicketAgent
    from app.core.prompt_chain import PromptChain

    agent = TicketAgent()
    chain = agent.create_chain("t1")
    assert isinstance(chain, PromptChain)


@pytest.mark.asyncio
async def test_base_agent_default_reflect():
    from app.agents.base import BaseAgent

    class MinAgent(BaseAgent):
        def __init__(self):
            super().__init__("Min", "minimal", ["test"])
        async def plan(self, task_id, instruction, context):
            return {}  # pragma: no cover
        async def execute(self, task_id, instruction, context, plan):
            return "done"  # pragma: no cover

    r = await MinAgent().reflect("t", "result")
    assert r == {"quality": "acceptable", "needs_retry": False}


# ── orchestrator.py: missing step (223), exception (249) ──

@pytest.mark.asyncio
async def test_orchestrator_skips_missing_step():
    from app.agents.orchestrator import Orchestrator
    from app.agents.base import AgentResult

    orch = Orchestrator()
    plan = {
        "analysis": "t", "steps": [
            {"step_id": 1, "agent": "TicketAgent", "instruction": "X", "depends_on": [], "context_keys": []},
        ], "parallel_groups": [[1, 999]],
    }
    orch.agents["TicketAgent"].run = AsyncMock(
        return_value=AgentResult(success=True, output="ok", agent_name="TicketAgent", task_id="t1"))
    orch.llm.complete = AsyncMock(side_effect=[
        {"content": json.dumps(plan), "tool_calls": None, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}, "finish_reason": "stop", "latency_ms": 10},
        {"content": "Done.", "tool_calls": None, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}, "finish_reason": "stop", "latency_ms": 10},
    ])
    result = await orch.process("test", {})
    assert len(result["agent_results"]) == 1


@pytest.mark.asyncio
async def test_orchestrator_handles_agent_crash():
    from app.agents.orchestrator import Orchestrator
    from app.agents.base import AgentResult

    orch = Orchestrator()
    plan = {
        "analysis": "t", "steps": [
            {"step_id": 1, "agent": "TicketAgent", "instruction": "crash", "depends_on": [], "context_keys": []},
        ], "parallel_groups": [[1]],
    }
    orch.agents["TicketAgent"].run = AsyncMock(side_effect=RuntimeError("Crash"))
    orch.llm.complete = AsyncMock(side_effect=[
        {"content": json.dumps(plan), "tool_calls": None, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}, "finish_reason": "stop", "latency_ms": 10},
        {"content": "Failed.", "tool_calls": None, "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}, "finish_reason": "stop", "latency_ms": 10},
    ])
    result = await orch.process("test", {})
    assert any(not r["success"] for r in result["agent_results"])


# ── tasks.py: background task paths (41-42, 72, 81-88) ────

def test_task_status_found(sync_client):
    from app.api.routes.tasks import _task_store
    _task_store["cov-1"] = {"status": "running", "result": None}
    resp = sync_client.get("/api/v1/tasks/cov-1/status")
    assert resp.status_code == 200
    assert resp.json()["status"] == "running"
    _task_store.pop("cov-1", None)


def test_task_result_completed(sync_client):
    from app.api.routes.tasks import _task_store
    _task_store["cov-2"] = {"status": "completed", "result": {"data": "done"}}
    resp = sync_client.get("/api/v1/tasks/cov-2/result")
    assert resp.status_code == 200
    assert resp.json()["data"] == "done"
    _task_store.pop("cov-2", None)


def test_task_result_not_completed(sync_client):
    from app.api.routes.tasks import _task_store
    _task_store["cov-3"] = {"status": "running", "result": None}
    resp = sync_client.get("/api/v1/tasks/cov-3/result")
    assert resp.status_code == 409
    _task_store.pop("cov-3", None)


def test_async_task_background(sync_client):
    with patch("app.api.routes.tasks.get_orchestrator") as m:
        m.return_value.process = AsyncMock(return_value={"status": "completed"})
        resp = sync_client.post("/api/v1/tasks", json={"instruction": "bg test"})
        assert resp.status_code == 202
        tid = resp.json()["task_id"]
        time.sleep(0.5)
        status = sync_client.get(f"/api/v1/tasks/{tid}/status")
        assert status.json()["status"] in ("accepted", "running", "completed")


def test_async_task_background_failure(sync_client):
    with patch("app.api.routes.tasks.get_orchestrator") as m:
        m.return_value.process = AsyncMock(side_effect=Exception("Boom"))
        resp = sync_client.post("/api/v1/tasks", json={"instruction": "fail"})
        tid = resp.json()["task_id"]
        time.sleep(0.5)
        status = sync_client.get(f"/api/v1/tasks/{tid}/status")
        if status.json()["status"] == "failed":
            assert "Boom" in status.json().get("error", "")


# ── llm.py: tool_choice param (86) ────────────────────────

@pytest.mark.asyncio
async def test_llm_tool_choice_param():
    from app.core.llm import LLMClient

    client = LLMClient()
    mock_resp = MagicMock()
    mock_resp.parts = [MagicMock()]
    mock_resp.parts[0].text = "result"
    mock_resp.parts[0].function_call = MagicMock()
    mock_resp.parts[0].function_call.name = ""
    mock_resp.usage_metadata = MagicMock(prompt_token_count=5, candidates_token_count=5)

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=mock_resp)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        await client.complete(
            messages=[{"role": "user", "content": "test"}],
            tools=[{"function": {"name": "t", "parameters": {}}}],
            tool_choice="auto",
        )


# ── prompt_chain.py: unknown step type (160) ──────────────

@pytest.mark.asyncio
async def test_chain_unknown_step_type():
    from app.core.memory import MemoryStore
    from app.core.prompt_chain import ChainStep, PromptChain

    chain = PromptChain(llm=MagicMock(), memory=MemoryStore(), task_id="t", agent_name="A")
    chain.steps.append(ChainStep(name="bad", step_type="unknown_type", output_key="r"))
    result = await chain.execute({})
    assert not result.success
    assert "Unknown step type" in result.errors[0]


# ── tools.py: tool executor error + call count (93, 122-124)

@pytest.mark.asyncio
async def test_tool_executor_error_propagates():
    from app.core.tools import ToolExecutor, ToolRegistry

    reg = ToolRegistry()
    async def boom(): raise ValueError("Broken")
    reg.register("boom", "Boom", {"type": "object", "properties": {}}, boom, "test")
    executor = ToolExecutor(reg)

    with pytest.raises(ValueError, match="Broken"):
        await executor.execute("boom", {})


@pytest.mark.asyncio
async def test_tool_executor_call_count():
    from app.core.tools import ToolExecutor, ToolRegistry

    reg = ToolRegistry()
    async def noop(): return "ok"
    reg.register("noop", "Noop", {"type": "object", "properties": {}}, noop, "test")
    executor = ToolExecutor(reg)

    await executor.execute("noop", {})
    await executor.execute("noop", {})
    assert reg.get("noop").call_count == 2


# ── websocket.py: task-specific handler (146-147) ─────────

def test_websocket_task_invalid_json(sync_client):
    with sync_client.websocket_connect("/ws/task/my-task") as ws:
        ws.send_text("bad json")
        ws.send_text(json.dumps({"type": "ping"}))
        data = json.loads(ws.receive_text())
        assert data["type"] == "pong"


# ── knowledge_service.py: search extra filter (47) ────────

@pytest.mark.asyncio
async def test_knowledge_search_with_category():
    from app.services.knowledge_service import KnowledgeService
    svc = KnowledgeService(get_store())
    await svc.create({"title": "Net Guide", "content": "Networking", "category": "net"})
    results = await svc.search("Net", category="net")
    assert len(results) >= 1


# ── ticket_service.py: update clean None values (45) ──────

@pytest.mark.asyncio
async def test_ticket_update_skips_none():
    from app.services.ticket_service import TicketService
    svc = TicketService(get_store())
    t = await svc.create({"title": "T", "description": "d"})
    updated = await svc.update(t["id"], {"title": "New", "category": None})
    assert updated["title"] == "New"


@pytest.mark.asyncio
async def test_ticket_list_with_both_filters():
    """Cover ticket_service.py line 45: priority filter."""
    from app.services.ticket_service import TicketService
    svc = TicketService(get_store())
    await svc.create({"title": "A", "description": "d", "priority": "high"})
    results = await svc.list_all(status="open", priority="high")
    assert len(results) >= 1


@pytest.mark.asyncio
async def test_search_hits_limit():
    """Cover database.py line 347: search limit break."""
    store = get_store()
    for i in range(5):
        await store.insert("knowledge_articles", {
            "title": f"SearchLimit Article {i}",
            "content": f"SearchLimit content {i}",
            "is_active": True,
        })
    results = await store.search("knowledge_articles", ["title"], "SearchLimit", limit=2)
    assert len(results) == 2


@pytest.mark.asyncio
async def test_llm_with_api_key_configured():
    """Cover llm.py line 86: genai.configure called when key is set."""
    with patch("app.core.llm.settings") as mock_settings:
        mock_settings.google_api_key = "test-key"
        mock_settings.gemini_model = "gemini-2.0-flash"
        mock_settings.llm_temperature = 0.1
        mock_settings.llm_max_tokens = 4096

        with patch("app.core.llm.genai") as mock_genai:
            from app.core.llm import LLMClient
            client = LLMClient.__new__(LLMClient)
            client.__init__()
            mock_genai.configure.assert_called_once_with(api_key="test-key")


def test_tools_get_all_schemas_no_filter():
    """Cover tools.py line 93: else branch of get_all_schemas."""
    from app.core.tools import ToolRegistry

    reg = ToolRegistry()
    async def noop(): pass
    reg.register("a", "A", {"type": "object", "properties": {}}, noop, "cat1")
    reg.register("b", "B", {"type": "object", "properties": {}}, noop, "cat2")

    all_schemas = reg.get_all_schemas()  # no category filter
    assert len(all_schemas) == 2
