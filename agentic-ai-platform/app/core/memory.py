"""
Memory store for agent context sharing.
Supports in-memory (dev) and Redis (prod) backends.
Provides short-term (conversation) and long-term (persistent) memory.
"""

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class MemoryEntry:
    """A single memory entry with metadata."""
    key: str
    value: Any
    agent: str
    memory_type: str  # "short_term" | "long_term" | "shared"
    timestamp: float = field(default_factory=time.time)
    ttl_seconds: Optional[int] = None
    tags: List[str] = field(default_factory=list)

    @property
    def is_expired(self) -> bool:
        if self.ttl_seconds is None:
            return False
        return (time.time() - self.timestamp) > self.ttl_seconds

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "agent": self.agent,
            "memory_type": self.memory_type,
            "timestamp": self.timestamp,
            "tags": self.tags,
        }


class MemoryStore:
    """
    In-memory store for agent context sharing.
    Organized by task_id so agents working on the same task share context.
    """

    def __init__(self):
        # task_id -> list of MemoryEntry
        self._task_memory: Dict[str, List[MemoryEntry]] = defaultdict(list)
        # Global shared memory across all tasks
        self._global_memory: Dict[str, MemoryEntry] = {}
        # Agent-specific persistent memory
        self._agent_memory: Dict[str, List[MemoryEntry]] = defaultdict(list)

    async def store(
        self,
        task_id: str,
        key: str,
        value: Any,
        agent: str,
        memory_type: str = "short_term",
        ttl_seconds: Optional[int] = 3600,
        tags: Optional[List[str]] = None,
    ) -> MemoryEntry:
        """Store a memory entry for a given task."""
        entry = MemoryEntry(
            key=key,
            value=value,
            agent=agent,
            memory_type=memory_type,
            ttl_seconds=ttl_seconds,
            tags=tags or [],
        )

        if memory_type == "shared":
            self._global_memory[key] = entry
        elif memory_type == "long_term":
            self._agent_memory[agent].append(entry)
        else:
            self._task_memory[task_id].append(entry)

        logger.debug("memory_stored", task_id=task_id, key=key, agent=agent, type=memory_type)
        return entry

    async def recall(
        self,
        task_id: str,
        key: Optional[str] = None,
        agent: Optional[str] = None,
        tags: Optional[List[str]] = None,
        memory_type: Optional[str] = None,
        limit: int = 50,
    ) -> List[MemoryEntry]:
        """
        Recall memory entries for a task.
        Filters by key, agent, tags, and memory_type.
        """
        entries: List[MemoryEntry] = []

        # Gather from task memory
        entries.extend(self._task_memory.get(task_id, []))

        # Include global shared memory
        entries.extend(self._global_memory.values())

        # Include agent-specific memory if agent is specified
        if agent:
            entries.extend(self._agent_memory.get(agent, []))

        # Filter expired
        entries = [e for e in entries if not e.is_expired]

        # Apply filters
        if key:
            entries = [e for e in entries if e.key == key]
        if agent and memory_type != "shared":
            entries = [e for e in entries if e.agent == agent]
        if tags:
            entries = [e for e in entries if any(t in e.tags for t in tags)]
        if memory_type:
            entries = [e for e in entries if e.memory_type == memory_type]

        # Sort by timestamp (newest first) and limit
        entries.sort(key=lambda e: e.timestamp, reverse=True)
        return entries[:limit]

    async def get_task_context(self, task_id: str) -> Dict[str, Any]:
        """
        Build a complete context dict for a task.
        Used to pass accumulated context from one agent to the next.
        """
        entries = await self.recall(task_id=task_id)
        context: Dict[str, Any] = {}

        for entry in entries:
            context[entry.key] = {
                "value": entry.value,
                "agent": entry.agent,
                "timestamp": entry.timestamp,
            }

        return context

    async def get_conversation_history(self, task_id: str) -> List[Dict[str, str]]:
        """Get ordered LLM message history for a task."""
        entries = await self.recall(
            task_id=task_id, tags=["conversation"], memory_type="short_term"
        )
        entries.sort(key=lambda e: e.timestamp)

        messages = []
        for entry in entries:
            if isinstance(entry.value, dict) and "role" in entry.value:
                messages.append(entry.value)

        return messages

    async def clear_task(self, task_id: str):
        """Clear all memory for a task."""
        if task_id in self._task_memory:
            del self._task_memory[task_id]
            logger.info("task_memory_cleared", task_id=task_id)

    async def clear_all(self):
        """Clear all memory (for testing)."""
        self._task_memory.clear()
        self._global_memory.clear()
        self._agent_memory.clear()

    def stats(self) -> Dict[str, int]:
        return {
            "active_tasks": len(self._task_memory),
            "total_task_entries": sum(len(v) for v in self._task_memory.values()),
            "global_entries": len(self._global_memory),
            "agent_entries": sum(len(v) for v in self._agent_memory.values()),
        }


# Singleton
_memory_store: Optional[MemoryStore] = None


def get_memory_store() -> MemoryStore:
    global _memory_store
    if _memory_store is None:
        _memory_store = MemoryStore()
    return _memory_store
