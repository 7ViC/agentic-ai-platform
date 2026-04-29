"""
Tests for core components: MemoryStore, ToolRegistry, ToolExecutor.
"""

import pytest

from app.core.memory import MemoryStore
from app.core.tools import ToolExecutor, ToolRegistry


# ── Memory Store Tests ─────────────────────────────────────

@pytest.mark.asyncio
async def test_memory_store_and_recall():
    store = MemoryStore()

    await store.store(
        task_id="task-1",
        key="finding",
        value="Server CPU at 95%",
        agent="TicketAgent",
    )

    entries = await store.recall(task_id="task-1")
    assert len(entries) == 1
    assert entries[0].value == "Server CPU at 95%"
    assert entries[0].agent == "TicketAgent"


@pytest.mark.asyncio
async def test_memory_task_context():
    store = MemoryStore()

    await store.store(task_id="task-2", key="step_1", value="data collected", agent="DataAgent")
    await store.store(task_id="task-2", key="step_2", value="analysis done", agent="TicketAgent")

    context = await store.get_task_context("task-2")
    assert "step_1" in context
    assert "step_2" in context
    assert context["step_1"]["value"] == "data collected"


@pytest.mark.asyncio
async def test_memory_shared_global():
    store = MemoryStore()

    await store.store(
        task_id="any",
        key="global_config",
        value={"max_retries": 3},
        agent="System",
        memory_type="shared",
    )

    # Should be visible from any task
    entries = await store.recall(task_id="other-task", memory_type="shared")
    assert len(entries) == 1
    assert entries[0].value == {"max_retries": 3}


@pytest.mark.asyncio
async def test_memory_clear_task():
    store = MemoryStore()

    await store.store(task_id="task-x", key="data", value="hello", agent="Agent")
    await store.clear_task("task-x")

    entries = await store.recall(task_id="task-x")
    # Only shared/global entries remain
    task_entries = [e for e in entries if e.memory_type == "short_term"]
    assert len(task_entries) == 0


@pytest.mark.asyncio
async def test_memory_stats():
    store = MemoryStore()

    await store.store(task_id="t1", key="a", value=1, agent="A")
    await store.store(task_id="t2", key="b", value=2, agent="B")

    stats = store.stats()
    assert stats["active_tasks"] == 2
    assert stats["total_task_entries"] == 2


# ── Tool Registry Tests ───────────────────────────────────

@pytest.mark.asyncio
async def test_tool_registration_and_execution():
    registry = ToolRegistry()

    async def greet(name: str = "World") -> str:
        return f"Hello, {name}!"

    registry.register(
        name="greet",
        description="Greets a person",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "default": "World"},
            },
        },
        function=greet,
        category="test",
    )

    # Verify registration
    assert registry.get("greet") is not None
    assert len(registry.get_by_category("test")) == 1

    # Verify schema
    schemas = registry.get_all_schemas(category="test")
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "greet"

    # Execute
    executor = ToolExecutor(registry)
    result = await executor.execute("greet", {"name": "Claude"})
    assert result == "Hello, Claude!"


@pytest.mark.asyncio
async def test_tool_not_found():
    registry = ToolRegistry()
    executor = ToolExecutor(registry)

    with pytest.raises(ValueError, match="Tool not found"):
        await executor.execute("nonexistent", {})


def test_tool_list():
    registry = ToolRegistry()

    async def noop():
        pass

    registry.register("tool_a", "Tool A", {"type": "object", "properties": {}}, noop, "cat1")
    registry.register("tool_b", "Tool B", {"type": "object", "properties": {}}, noop, "cat2")

    tools = registry.list_tools()
    assert len(tools) == 2
    names = {t["name"] for t in tools}
    assert names == {"tool_a", "tool_b"}


# ── Built-in Tools Tests ──────────────────────────────────

@pytest.mark.asyncio
async def test_builtin_tools_registered():
    from app.core.tools import get_tool_registry

    registry = get_tool_registry()

    required_tools = [
        "search_tickets",
        "create_ticket",
        "query_database",
        "send_notification",
        "lookup_user",
        "check_approval_policy",
        "search_knowledge_base",
        "create_knowledge_article",
        "create_approval_request",
        "run_diagnostic",
    ]

    for tool_name in required_tools:
        assert registry.get(tool_name) is not None, f"Missing built-in tool: {tool_name}"


@pytest.mark.asyncio
async def test_builtin_tool_execution():
    from app.core.tools import get_tool_executor

    executor = get_tool_executor()

    result = await executor.execute("search_tickets", {"query": "production error"})
    assert result["tool"] == "search_tickets"
    assert "results" in result

    result = await executor.execute("run_diagnostic", {"system": "api-gateway"})
    assert result["status"] == "healthy"

    result = await executor.execute("check_approval_policy", {
        "request_type": "purchase",
        "amount": 500,
    })
    assert result["auto_approve"] is True  # Under $1000 threshold
