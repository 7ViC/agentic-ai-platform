"""
Base agent class with common lifecycle, tool-calling, and memory integration.
All specialized agents inherit from this.
"""

import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import structlog

from app.core.llm import LLMClient, get_llm_client
from app.core.memory import MemoryStore, get_memory_store
from app.core.prompt_chain import PromptChain
from app.core.tools import ToolExecutor, ToolRegistry, get_tool_executor, get_tool_registry

logger = structlog.get_logger(__name__)


class AgentResult:
    """Standardized agent output."""

    def __init__(
        self,
        success: bool,
        output: Any,
        agent_name: str,
        task_id: str,
        iterations: int = 0,
        execution_time_ms: float = 0,
        tool_calls: Optional[List[Dict]] = None,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.success = success
        self.output = output
        self.agent_name = agent_name
        self.task_id = task_id
        self.iterations = iterations
        self.execution_time_ms = execution_time_ms
        self.tool_calls = tool_calls or []
        self.error = error
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "output": self.output,
            "agent_name": self.agent_name,
            "task_id": self.task_id,
            "iterations": self.iterations,
            "execution_time_ms": self.execution_time_ms,
            "tool_calls_count": len(self.tool_calls),
            "error": self.error,
            "metadata": self.metadata,
        }


class BaseAgent(ABC):
    """
    Abstract base class for all AI agents.

    Lifecycle:
    1. plan()      — Analyze the task and create an execution plan
    2. execute()   — Run the plan using LLM + tools
    3. reflect()   — Evaluate the result quality
    """

    def __init__(
        self,
        name: str,
        description: str,
        capabilities: List[str],
        tool_categories: Optional[List[str]] = None,
    ):
        self.name = name
        self.description = description
        self.capabilities = capabilities
        self.tool_categories = tool_categories or []
        self.tasks_completed = 0

        # Core dependencies
        self.llm: LLMClient = get_llm_client()
        self.memory: MemoryStore = get_memory_store()
        self.tool_registry: ToolRegistry = get_tool_registry()
        self.tool_executor: ToolExecutor = get_tool_executor()

    @property
    def system_prompt(self) -> str:
        """System prompt that defines the agent's personality and role."""
        return f"""You are {self.name}, an AI agent specialized in: {self.description}.

Your capabilities include: {', '.join(self.capabilities)}.

RULES:
1. Always use the available tools to gather information before making decisions.
2. Be precise and actionable in your responses.
3. If you cannot complete a task, explain what is missing and what steps are needed.
4. Store important findings in memory for other agents to use.
5. Provide structured output that can be parsed programmatically.

Respond in a professional, concise manner focused on enterprise operations."""

    def get_tools(self) -> List[Dict[str, Any]]:
        """Get tool schemas relevant to this agent."""
        tools = []
        for cat in self.tool_categories:
            tools.extend(self.tool_registry.get_all_schemas(category=cat))
        return tools

    def create_chain(self, task_id: str) -> PromptChain:
        """Create a prompt chain for this agent."""
        return PromptChain(
            llm=self.llm,
            memory=self.memory,
            task_id=task_id,
            agent_name=self.name,
        )

    async def run(self, task_id: str, instruction: str, context: Optional[Dict[str, Any]] = None) -> AgentResult:
        """
        Main entry point. Runs the full agent lifecycle:
        plan → execute → reflect → store results.
        """
        start = time.monotonic()
        context = context or {}

        logger.info("agent_run_start", agent=self.name, task_id=task_id)

        try:
            # Store instruction in memory
            await self.memory.store(
                task_id=task_id,
                key="instruction",
                value=instruction,
                agent=self.name,
                tags=["instruction"],
            )

            # Plan
            plan = await self.plan(task_id, instruction, context)
            await self.memory.store(
                task_id=task_id,
                key=f"{self.name}_plan",
                value=plan,
                agent=self.name,
                tags=["plan"],
            )

            # Execute
            result = await self.execute(task_id, instruction, context, plan)

            # Reflect
            reflection = await self.reflect(task_id, result)

            execution_time = (time.monotonic() - start) * 1000
            self.tasks_completed += 1

            agent_result = AgentResult(
                success=True,
                output=result,
                agent_name=self.name,
                task_id=task_id,
                execution_time_ms=round(execution_time, 2),
                metadata={"plan": plan, "reflection": reflection},
            )

            # Store result in memory
            await self.memory.store(
                task_id=task_id,
                key=f"{self.name}_result",
                value=agent_result.to_dict(),
                agent=self.name,
                tags=["result"],
            )

            logger.info("agent_run_complete", agent=self.name, task_id=task_id, time_ms=execution_time)
            return agent_result

        except Exception as e:
            execution_time = (time.monotonic() - start) * 1000
            logger.error("agent_run_failed", agent=self.name, task_id=task_id, error=str(e))

            return AgentResult(
                success=False,
                output=None,
                agent_name=self.name,
                task_id=task_id,
                execution_time_ms=round(execution_time, 2),
                error=str(e),
            )

    @abstractmethod
    async def plan(self, task_id: str, instruction: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze the task and create an execution plan."""
        ...  # pragma: no cover

    @abstractmethod
    async def execute(
        self, task_id: str, instruction: str, context: Dict[str, Any], plan: Dict[str, Any]
    ) -> Any:
        """Execute the plan."""
        ...  # pragma: no cover

    async def reflect(self, task_id: str, result: Any) -> Dict[str, Any]:
        """Evaluate the quality of the result. Override for custom reflection."""
        return {"quality": "acceptable", "needs_retry": False}

    def info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "capabilities": self.capabilities,
            "tool_categories": self.tool_categories,
            "tasks_completed": self.tasks_completed,
        }
