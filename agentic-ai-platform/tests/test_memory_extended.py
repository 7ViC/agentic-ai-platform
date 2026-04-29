"""
Additional memory store tests covering edge cases:
TTL expiry, conversation history, tag filtering, clear_all.
"""

import time

import pytest

from app.core.memory import MemoryEntry, MemoryStore


@pytest.mark.asyncio
async def test_memory_entry_not_expired():
    entry = MemoryEntry(
        key="test", value="val", agent="A", memory_type="short_term", ttl_seconds=3600
    )
    assert entry.is_expired is False


@pytest.mark.asyncio
async def test_memory_entry_expired():
    entry = MemoryEntry(
        key="test",
        value="val",
        agent="A",
        memory_type="short_term",
        ttl_seconds=0,
        timestamp=time.time() - 10,
    )
    assert entry.is_expired is True


@pytest.mark.asyncio
async def test_memory_entry_no_ttl_never_expires():
    entry = MemoryEntry(
        key="test",
        value="val",
        agent="A",
        memory_type="short_term",
        ttl_seconds=None,
        timestamp=time.time() - 999999,
    )
    assert entry.is_expired is False


def test_memory_entry_to_dict():
    entry = MemoryEntry(
        key="k", value="v", agent="A", memory_type="short_term", tags=["tag1"]
    )
    d = entry.to_dict()
    assert d["key"] == "k"
    assert d["value"] == "v"
    assert d["agent"] == "A"
    assert d["tags"] == ["tag1"]


@pytest.mark.asyncio
async def test_memory_recall_by_tag():
    store = MemoryStore()

    await store.store("t1", "a", "val_a", "A", tags=["important"])
    await store.store("t1", "b", "val_b", "A", tags=["debug"])
    await store.store("t1", "c", "val_c", "A", tags=["important", "debug"])

    results = await store.recall("t1", tags=["important"])
    values = [e.value for e in results]
    assert "val_a" in values
    assert "val_c" in values
    assert "val_b" not in values


@pytest.mark.asyncio
async def test_memory_recall_by_key():
    store = MemoryStore()

    await store.store("t1", "alpha", "1", "A")
    await store.store("t1", "beta", "2", "A")

    results = await store.recall("t1", key="alpha")
    assert len(results) == 1
    assert results[0].value == "1"


@pytest.mark.asyncio
async def test_memory_recall_by_memory_type():
    store = MemoryStore()

    await store.store("t1", "x", "short", "A", memory_type="short_term")
    await store.store("t1", "y", "long", "A", memory_type="long_term")

    short = await store.recall("t1", memory_type="short_term", agent="A")
    assert all(e.memory_type == "short_term" for e in short)


@pytest.mark.asyncio
async def test_memory_recall_limit():
    store = MemoryStore()

    for i in range(10):
        await store.store("t1", f"key_{i}", f"val_{i}", "A")

    results = await store.recall("t1", limit=3)
    assert len(results) == 3


@pytest.mark.asyncio
async def test_memory_recall_excludes_expired():
    store = MemoryStore()

    # Store with already-expired TTL
    await store.store("t1", "old", "expired_val", "A", ttl_seconds=0)
    # Manually set timestamp to the past
    store._task_memory["t1"][0].timestamp = time.time() - 10

    await store.store("t1", "new", "fresh_val", "A", ttl_seconds=3600)

    results = await store.recall("t1")
    values = [e.value for e in results]
    assert "fresh_val" in values
    assert "expired_val" not in values


@pytest.mark.asyncio
async def test_memory_conversation_history():
    store = MemoryStore()

    await store.store("t1", "msg_1", {"role": "user", "content": "Hello"}, "A",
                      tags=["conversation"])
    await store.store("t1", "msg_2", {"role": "assistant", "content": "Hi there!"}, "A",
                      tags=["conversation"])
    await store.store("t1", "other", "not a message", "A", tags=["data"])

    history = await store.get_conversation_history("t1")
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_memory_conversation_history_non_dict_ignored():
    store = MemoryStore()

    await store.store("t1", "msg_1", "just a string", "A", tags=["conversation"])
    await store.store("t1", "msg_2", {"role": "user", "content": "real msg"}, "A",
                      tags=["conversation"])

    history = await store.get_conversation_history("t1")
    assert len(history) == 1


@pytest.mark.asyncio
async def test_memory_clear_all():
    store = MemoryStore()

    await store.store("t1", "a", "1", "A")
    await store.store("t2", "b", "2", "B")
    await store.store("any", "g", "global", "S", memory_type="shared")
    await store.store("any", "l", "long", "A", memory_type="long_term")

    await store.clear_all()

    stats = store.stats()
    assert stats["active_tasks"] == 0
    assert stats["total_task_entries"] == 0
    assert stats["global_entries"] == 0
    assert stats["agent_entries"] == 0


@pytest.mark.asyncio
async def test_memory_long_term_recalled_by_agent():
    store = MemoryStore()

    await store.store("any", "pref", {"theme": "dark"}, "TicketAgent", memory_type="long_term")

    # Long-term memory is agent-specific
    results = await store.recall("some-task", agent="TicketAgent")
    assert any(e.value == {"theme": "dark"} for e in results)


@pytest.mark.asyncio
async def test_memory_store_returns_entry():
    store = MemoryStore()
    entry = await store.store("t1", "key", "value", "Agent")
    assert isinstance(entry, MemoryEntry)
    assert entry.key == "key"
    assert entry.value == "value"
