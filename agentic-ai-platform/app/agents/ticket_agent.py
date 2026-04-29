"""
Ticket Resolution Agent — Autonomously triages, diagnoses, and resolves support tickets.
"""

import json
from typing import Any, Dict, Optional

import structlog

from app.agents.base import BaseAgent

logger = structlog.get_logger(__name__)


class TicketAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="TicketAgent",
            description="Autonomous ticket triage, diagnosis, and resolution",
            capabilities=[
                "Classify ticket priority and category",
                "Search for similar resolved tickets",
                "Diagnose issues using system diagnostics",
                "Propose and apply resolutions",
                "Escalate complex issues to human operators",
            ],
            tool_categories=["tickets", "knowledge", "notifications", "operations"],
        )

    async def plan(self, task_id: str, instruction: str, context: Dict[str, Any]) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""Analyze this support ticket and create an action plan.

Ticket: {instruction}
Context: {json.dumps(context, default=str)}

Respond in JSON with:
{{
    "classification": {{
        "category": "string",
        "priority": "low|medium|high|critical",
        "complexity": "simple|moderate|complex"
    }},
    "diagnosis_steps": ["step1", "step2"],
    "resolution_strategy": "string",
    "requires_escalation": false,
    "estimated_time_minutes": 5
}}""",
            },
        ]

        response = await self.llm.complete(
            messages=messages,
            response_format={"type": "json_object"},
        )

        try:
            return json.loads(response["content"])
        except (json.JSONDecodeError, TypeError):
            return {
                "classification": {"category": "general", "priority": "medium", "complexity": "moderate"},
                "diagnosis_steps": ["Investigate the issue"],
                "resolution_strategy": "Standard troubleshooting",
                "requires_escalation": False,
            }

    async def execute(
        self, task_id: str, instruction: str, context: Dict[str, Any], plan: Dict[str, Any]
    ) -> Any:
        tools = self.get_tools()

        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""Execute the resolution plan for this ticket.

Ticket: {instruction}
Plan: {json.dumps(plan, default=str)}

Steps:
1. Search for similar tickets or knowledge base articles
2. Run diagnostics if needed
3. Propose a resolution
4. Notify relevant stakeholders

Provide a final resolution summary.""",
            },
        ]

        result = await self.llm.complete_with_tools(
            messages=messages,
            tools=tools,
            tool_executor=self.tool_executor,
            max_iterations=plan.get("estimated_iterations", 5),
        )

        return {
            "resolution": result["content"],
            "tool_calls": result["tool_results"],
            "iterations": result["iterations"],
            "plan": plan,
        }

    async def reflect(self, task_id: str, result: Any) -> Dict[str, Any]:
        if not result or not result.get("resolution"):
            return {"quality": "poor", "needs_retry": True, "reason": "No resolution generated"}

        return {
            "quality": "good",
            "needs_retry": False,
            "iterations_used": result.get("iterations", 0),
            "tools_used": len(result.get("tool_calls", [])),
        }
