"""
Approval Routing Agent — Manages approval workflows with policy checks and escalation.
"""

import json
from typing import Any, Dict

import structlog

from app.agents.base import BaseAgent

logger = structlog.get_logger(__name__)


class ApprovalAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="ApprovalAgent",
            description="Intelligent approval routing with policy compliance and escalation",
            capabilities=[
                "Check approval policies and thresholds",
                "Route requests to appropriate approvers",
                "Auto-approve within policy limits",
                "Escalate high-risk or out-of-policy requests",
                "Track approval chain and audit trail",
            ],
            tool_categories=["approvals", "users", "notifications"],
        )

    async def plan(self, task_id: str, instruction: str, context: Dict[str, Any]) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""Analyze this approval request and create a routing plan.

Request: {instruction}
Context: {json.dumps(context, default=str)}

Respond in JSON:
{{
    "request_type": "string",
    "risk_level": "low|medium|high",
    "policy_check_needed": true,
    "auto_approve_eligible": false,
    "approval_chain": ["approver1"],
    "escalation_trigger": "string or null",
    "estimated_approval_time_hours": 24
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
                "request_type": "general",
                "risk_level": "medium",
                "policy_check_needed": True,
                "auto_approve_eligible": False,
                "approval_chain": ["manager"],
            }

    async def execute(
        self, task_id: str, instruction: str, context: Dict[str, Any], plan: Dict[str, Any]
    ) -> Any:
        tools = self.get_tools()

        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""Execute the approval routing plan.

Request: {instruction}
Plan: {json.dumps(plan, default=str)}

Steps:
1. Check the approval policy for this request type
2. If auto-approve eligible, approve and notify
3. Otherwise, identify the right approvers and route
4. Send notifications to approvers
5. Provide status summary

Provide the final approval routing result.""",
            },
        ]

        result = await self.llm.complete_with_tools(
            messages=messages,
            tools=tools,
            tool_executor=self.tool_executor,
            max_iterations=5,
        )

        return {
            "routing_result": result["content"],
            "tool_calls": result["tool_results"],
            "iterations": result["iterations"],
            "plan": plan,
        }
