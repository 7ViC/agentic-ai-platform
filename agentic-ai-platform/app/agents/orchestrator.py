"""
Orchestrator Agent — The brain of the platform.
Decomposes complex tasks into sub-tasks, routes them to specialized agents,
manages execution flow, and synthesizes final results.
"""

import asyncio
import json
import time
import uuid
from typing import Any, Dict, List, Optional

import structlog

from app.agents.base import AgentResult, BaseAgent
from app.config import get_settings
from app.core.llm import get_llm_client
from app.core.memory import get_memory_store

logger = structlog.get_logger(__name__)
settings = get_settings()


def _emit_ws(task_id: str, event: str, data: dict):  # pragma: no cover
    """Fire-and-forget WebSocket event (non-blocking)."""
    try:
        from app.api.websocket import get_ws_manager
        import asyncio
        manager = get_ws_manager()
        asyncio.ensure_future(manager.send_event(task_id, event, data))
    except Exception:
        pass  # WebSocket is best-effort


class Orchestrator:
    """
    Multi-agent orchestrator with dynamic task decomposition.

    Flow:
    1. Receive a high-level instruction
    2. Use LLM to decompose into sub-tasks with agent assignments
    3. Execute sub-tasks (sequentially or in parallel)
    4. Collect results and synthesize a final response
    """

    AGENT_REGISTRY: Dict[str, type] = {}

    def __init__(self):
        self.llm = get_llm_client()
        self.memory = get_memory_store()
        self.agents: Dict[str, BaseAgent] = {}
        self.max_concurrent = settings.orchestrator_max_concurrent_agents
        self._initialize_agents()

    def _initialize_agents(self):
        """Lazily import and instantiate all registered agents."""
        from app.agents.approval_agent import ApprovalAgent
        from app.agents.data_retrieval_agent import DataRetrievalAgent
        from app.agents.knowledge_agent import KnowledgeAgent
        from app.agents.ticket_agent import TicketAgent

        self.agents = {
            "TicketAgent": TicketAgent(),
            "DataRetrievalAgent": DataRetrievalAgent(),
            "ApprovalAgent": ApprovalAgent(),
            "KnowledgeAgent": KnowledgeAgent(),
        }

    @property
    def system_prompt(self) -> str:
        agent_descriptions = "\n".join(
            f"- {name}: {agent.description} | Capabilities: {', '.join(agent.capabilities)}"
            for name, agent in self.agents.items()
        )

        return f"""You are the Orchestrator, the central intelligence of an enterprise AI operations platform.

Your job is to decompose complex user requests into sub-tasks and assign them to the right specialized agents.

AVAILABLE AGENTS:
{agent_descriptions}

RULES:
1. Break down complex requests into clear, actionable sub-tasks.
2. Assign each sub-task to the most appropriate agent.
3. Specify execution order — some tasks can run in parallel, others must be sequential.
4. Include context that each agent needs from previous steps.
5. If a request is simple, assign it to a single agent directly.

You must respond with a valid JSON execution plan."""

    async def process(
        self,
        instruction: str,
        context: Optional[Dict[str, Any]] = None,
        task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Main entry point: process a natural-language instruction.
        Returns the orchestrated result.
        """
        task_id = task_id or str(uuid.uuid4())
        context = context or {}
        start = time.monotonic()

        logger.info("orchestrator_start", task_id=task_id, instruction=instruction[:100])
        _emit_ws(task_id, "task_started", {"instruction": instruction[:200], "task_id": task_id})

        try:
            # Step 1: Decompose the task
            plan = await self._decompose(task_id, instruction, context)
            _emit_ws(task_id, "plan_created", {
                "steps": len(plan.get("steps", [])),
                "agents": [s.get("agent", "") for s in plan.get("steps", [])],
            })

            # Store plan in memory
            await self.memory.store(
                task_id=task_id,
                key="orchestrator_plan",
                value=plan,
                agent="Orchestrator",
                tags=["plan"],
            )

            # Step 2: Execute the plan
            results = await self._execute_plan(task_id, plan, context)

            # Step 3: Synthesize results
            _emit_ws(task_id, "synthesizing", {"agents_completed": len(results)})
            synthesis = await self._synthesize(task_id, instruction, plan, results)

            execution_time = (time.monotonic() - start) * 1000

            final_result = {
                "task_id": task_id,
                "status": "completed",
                "instruction": instruction,
                "plan": plan,
                "agent_results": [r.to_dict() for r in results],
                "synthesis": synthesis,
                "execution_time_ms": round(execution_time, 2),
                "agents_used": list({r.agent_name for r in results}),
            }

            logger.info(
                "orchestrator_complete",
                task_id=task_id,
                agents_used=final_result["agents_used"],
                time_ms=execution_time,
            )

            _emit_ws(task_id, "task_completed", {
                "status": "completed",
                "agents_used": final_result["agents_used"],
                "execution_time_ms": round(execution_time, 2),
            })

            return final_result

        except Exception as e:
            logger.error("orchestrator_failed", task_id=task_id, error=str(e))
            _emit_ws(task_id, "task_failed", {"error": str(e)})
            return {
                "task_id": task_id,
                "status": "failed",
                "error": str(e),
                "instruction": instruction,
                "execution_time_ms": (time.monotonic() - start) * 1000,
            }

    async def _decompose(
        self, task_id: str, instruction: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Use LLM to decompose instruction into an execution plan."""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""Decompose this request into an execution plan.

REQUEST: {instruction}
CONTEXT: {json.dumps(context, default=str)}

Respond with a JSON plan:
{{
    "analysis": "Brief analysis of the request",
    "steps": [
        {{
            "step_id": 1,
            "agent": "AgentName",
            "instruction": "Specific instruction for the agent",
            "depends_on": [],
            "context_keys": []
        }}
    ],
    "parallel_groups": [[1], [2, 3]],
    "estimated_total_time_seconds": 30
}}

Steps in the same parallel_group array run concurrently.
Each step in a later group waits for all earlier groups to complete.""",
            },
        ]

        response = await self.llm.complete(
            messages=messages,
            response_format={"type": "json_object"},
        )

        try:
            plan = json.loads(response["content"])
        except (json.JSONDecodeError, TypeError):
            # Fallback: single-agent plan
            plan = {
                "analysis": "Direct routing to most relevant agent",
                "steps": [
                    {
                        "step_id": 1,
                        "agent": self._guess_agent(instruction),
                        "instruction": instruction,
                        "depends_on": [],
                        "context_keys": [],
                    }
                ],
                "parallel_groups": [[1]],
            }

        return plan

    async def _execute_plan(
        self, task_id: str, plan: Dict[str, Any], context: Dict[str, Any]
    ) -> List[AgentResult]:
        """Execute the plan respecting parallel groups and dependencies."""
        all_results: List[AgentResult] = []
        step_results: Dict[int, AgentResult] = {}

        parallel_groups = plan.get("parallel_groups", [[s["step_id"] for s in plan["steps"]]])
        steps_by_id = {s["step_id"]: s for s in plan["steps"]}

        for group in parallel_groups:
            # Build tasks for this parallel group
            tasks = []
            for step_id in group:
                step = steps_by_id.get(step_id)
                if not step:
                    continue

                # Build context from dependent steps
                step_context = dict(context)
                for dep_id in step.get("depends_on", []):
                    if dep_id in step_results:
                        dep_result = step_results[dep_id]
                        step_context[f"step_{dep_id}_result"] = dep_result.output

                tasks.append(self._execute_step(task_id, step, step_context))

            # Execute group in parallel (bounded concurrency)
            semaphore = asyncio.Semaphore(self.max_concurrent)

            async def bounded_task(coro):
                async with semaphore:
                    return await coro

            results = await asyncio.gather(
                *[bounded_task(t) for t in tasks],
                return_exceptions=True,
            )

            # Collect results
            for step_id, result in zip(group, results):
                if isinstance(result, Exception):
                    result = AgentResult(
                        success=False,
                        output=None,
                        agent_name="unknown",
                        task_id=task_id,
                        error=str(result),
                    )
                step_results[step_id] = result
                all_results.append(result)

        return all_results

    async def _execute_step(
        self, task_id: str, step: Dict[str, Any], context: Dict[str, Any]
    ) -> AgentResult:
        """Execute a single step by routing to the appropriate agent."""
        agent_name = step["agent"]
        agent = self.agents.get(agent_name)

        _emit_ws(task_id, "agent_started", {
            "agent": agent_name,
            "step_id": step.get("step_id"),
            "instruction": step["instruction"][:150],
        })

        if not agent:
            _emit_ws(task_id, "agent_error", {"agent": agent_name, "error": "Agent not found"})
            return AgentResult(
                success=False,
                output=None,
                agent_name=agent_name,
                task_id=task_id,
                error=f"Agent not found: {agent_name}",
            )

        result = await agent.run(
            task_id=f"{task_id}_step_{step['step_id']}",
            instruction=step["instruction"],
            context=context,
        )

        _emit_ws(task_id, "agent_completed", {
            "agent": agent_name,
            "success": result.success,
            "execution_time_ms": result.execution_time_ms,
            "tools_used": len(result.tool_calls),
        })

        return result

    async def _synthesize(
        self,
        task_id: str,
        instruction: str,
        plan: Dict[str, Any],
        results: List[AgentResult],
    ) -> str:
        """Synthesize all agent results into a final coherent response."""
        results_summary = "\n\n".join(
            f"**{r.agent_name}** (success={r.success}):\n{json.dumps(r.output, default=str)[:1000]}"
            for r in results
        )

        messages = [
            {"role": "system", "content": "You are a synthesis agent. Combine multiple agent results into a clear, actionable summary for the user."},
            {
                "role": "user",
                "content": f"""Original request: {instruction}

Agent results:
{results_summary}

Synthesize these results into a single, coherent response that:
1. Directly addresses the original request
2. Highlights key findings and actions taken
3. Notes any issues or items requiring attention
4. Provides next steps if applicable""",
            },
        ]

        response = await self.llm.complete(messages=messages)
        return response["content"] or "Synthesis complete."

    def _guess_agent(self, instruction: str) -> str:
        """Simple heuristic to guess the best agent for a single instruction."""
        lower = instruction.lower()
        if any(w in lower for w in ["ticket", "issue", "bug", "error", "fix", "resolve"]):
            return "TicketAgent"
        elif any(w in lower for w in ["data", "query", "report", "fetch", "retrieve", "analytics"]):
            return "DataRetrievalAgent"
        elif any(w in lower for w in ["approve", "approval", "budget", "purchase", "request"]):
            return "ApprovalAgent"
        elif any(w in lower for w in ["knowledge", "article", "document", "search", "faq"]):
            return "KnowledgeAgent"
        else:
            return "TicketAgent"

    def get_agent_info(self) -> List[Dict[str, Any]]:
        return [agent.info() for agent in self.agents.values()]


# Singleton
_orchestrator: Optional[Orchestrator] = None


def get_orchestrator() -> Orchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = Orchestrator()
    return _orchestrator
