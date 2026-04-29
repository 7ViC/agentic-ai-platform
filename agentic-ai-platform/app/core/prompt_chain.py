"""
Prompt chaining engine for multi-step agent reasoning.
Supports sequential chains, conditional branching, and parallel fan-out.
"""

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, List, Optional

import structlog

from app.core.llm import LLMClient
from app.core.memory import MemoryStore

logger = structlog.get_logger(__name__)


class ChainStepType(str, Enum):
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    CONDITIONAL = "conditional"
    TRANSFORM = "transform"
    PARALLEL = "parallel"


@dataclass
class ChainStep:
    """A single step in a prompt chain."""
    name: str
    step_type: ChainStepType
    prompt_template: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    condition: Optional[Callable[[Dict], bool]] = None
    transform_fn: Optional[Callable[[Dict], Any]] = None
    parallel_steps: Optional[List["ChainStep"]] = None
    output_key: str = "result"
    max_tokens: int = 2048
    temperature: float = 0.1


@dataclass
class ChainResult:
    """Result of a prompt chain execution."""
    success: bool
    outputs: Dict[str, Any] = field(default_factory=dict)
    steps_executed: List[str] = field(default_factory=list)
    total_tokens: int = 0
    execution_time_ms: float = 0
    errors: List[str] = field(default_factory=list)


class PromptChain:
    """
    Execute a chain of LLM calls, tool invocations, and transforms.
    Each step can access outputs from previous steps via the context dict.
    """

    def __init__(
        self,
        llm: LLMClient,
        memory: MemoryStore,
        task_id: str,
        agent_name: str,
    ):
        self.llm = llm
        self.memory = memory
        self.task_id = task_id
        self.agent_name = agent_name
        self.steps: List[ChainStep] = []
        self.context: Dict[str, Any] = {}

    def add_step(self, step: ChainStep) -> "PromptChain":
        """Fluent API for adding steps."""
        self.steps.append(step)
        return self

    def add_llm_step(
        self,
        name: str,
        prompt_template: str,
        output_key: str = "result",
        **kwargs,
    ) -> "PromptChain":
        """Convenience: add an LLM call step."""
        return self.add_step(ChainStep(
            name=name,
            step_type=ChainStepType.LLM_CALL,
            prompt_template=prompt_template,
            output_key=output_key,
            **kwargs,
        ))

    def add_transform_step(
        self,
        name: str,
        transform_fn: Callable[[Dict], Any],
        output_key: str = "result",
    ) -> "PromptChain":
        """Convenience: add a data transform step."""
        return self.add_step(ChainStep(
            name=name,
            step_type=ChainStepType.TRANSFORM,
            transform_fn=transform_fn,
            output_key=output_key,
        ))

    async def execute(self, initial_context: Optional[Dict[str, Any]] = None) -> ChainResult:
        """Execute all steps in the chain sequentially."""
        start = time.monotonic()
        self.context = initial_context or {}
        result = ChainResult(success=True)

        # Load memory context
        memory_context = await self.memory.get_task_context(self.task_id)
        self.context["memory"] = memory_context

        for step in self.steps:
            try:
                logger.info("chain_step_start", step=step.name, type=step.step_type)

                step_output = await self._execute_step(step)

                self.context[step.output_key] = step_output
                result.outputs[step.output_key] = step_output
                result.steps_executed.append(step.name)

                # Store in memory
                await self.memory.store(
                    task_id=self.task_id,
                    key=f"chain_{step.name}",
                    value=step_output,
                    agent=self.agent_name,
                    memory_type="short_term",
                )

                logger.info("chain_step_complete", step=step.name)

            except Exception as e:
                logger.error("chain_step_failed", step=step.name, error=str(e))
                result.errors.append(f"{step.name}: {str(e)}")
                result.success = False
                break

        result.execution_time_ms = (time.monotonic() - start) * 1000
        return result

    async def _execute_step(self, step: ChainStep) -> Any:
        """Execute a single chain step."""
        if step.step_type == ChainStepType.LLM_CALL:
            return await self._execute_llm_step(step)
        elif step.step_type == ChainStepType.TRANSFORM:
            return await self._execute_transform_step(step)
        elif step.step_type == ChainStepType.CONDITIONAL:
            return await self._execute_conditional_step(step)
        elif step.step_type == ChainStepType.PARALLEL:
            return await self._execute_parallel_step(step)
        else:
            raise ValueError(f"Unknown step type: {step.step_type}")

    async def _execute_llm_step(self, step: ChainStep) -> str:
        """Execute an LLM call step, rendering the prompt template with context."""
        prompt = step.prompt_template.format(**self.context)

        messages = [{"role": "user", "content": prompt}]
        response = await self.llm.complete(
            messages=messages,
            tools=step.tools,
            max_tokens=step.max_tokens,
            temperature=step.temperature,
        )
        return response["content"] or ""

    async def _execute_transform_step(self, step: ChainStep) -> Any:
        """Execute a data transformation step."""
        if step.transform_fn is None:
            raise ValueError(f"Transform step '{step.name}' has no transform_fn")
        return step.transform_fn(self.context)

    async def _execute_conditional_step(self, step: ChainStep) -> Any:
        """Execute a step only if the condition is met."""
        if step.condition and step.condition(self.context):
            return await self._execute_llm_step(step)
        return None

    async def _execute_parallel_step(self, step: ChainStep) -> List[Any]:
        """Execute multiple sub-steps in parallel."""
        if not step.parallel_steps:
            return []

        tasks = [self._execute_step(s) for s in step.parallel_steps]
        return await asyncio.gather(*tasks, return_exceptions=True)
