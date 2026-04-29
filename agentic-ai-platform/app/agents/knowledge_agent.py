"""
Knowledge Management Agent — Searches, curates, and generates knowledge content.
"""

import json
from typing import Any, Dict

import structlog

from app.agents.base import BaseAgent

logger = structlog.get_logger(__name__)


class KnowledgeAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="KnowledgeAgent",
            description="Knowledge base search, curation, and content generation",
            capabilities=[
                "Search and retrieve knowledge articles",
                "Generate new knowledge articles from resolved issues",
                "Categorize and tag content",
                "Identify knowledge gaps",
                "Recommend related articles",
            ],
            tool_categories=["knowledge", "data"],
        )

    async def plan(self, task_id: str, instruction: str, context: Dict[str, Any]) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""Plan a knowledge management action for this request.

Request: {instruction}
Context: {json.dumps(context, default=str)}

Respond in JSON:
{{
    "action": "search|create|update|gap_analysis",
    "search_queries": ["query1"],
    "categories": ["category1"],
    "content_type": "article|faq|runbook|guide",
    "quality_check": true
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
                "action": "search",
                "search_queries": [instruction],
                "categories": [],
                "content_type": "article",
            }

    async def execute(
        self, task_id: str, instruction: str, context: Dict[str, Any], plan: Dict[str, Any]
    ) -> Any:
        tools = self.get_tools()
        action = plan.get("action", "search")

        if action == "search":
            prompt = f"""Search the knowledge base for: {instruction}
Plan: {json.dumps(plan, default=str)}

Search for relevant articles, summarize findings, and recommend related content."""
        elif action == "create":
            prompt = f"""Create a new knowledge article based on: {instruction}
Plan: {json.dumps(plan, default=str)}

Generate a well-structured article with title, content, category, and tags."""
        else:
            prompt = f"""Execute knowledge management action '{action}' for: {instruction}
Plan: {json.dumps(plan, default=str)}

Provide structured results."""

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        result = await self.llm.complete_with_tools(
            messages=messages,
            tools=tools,
            tool_executor=self.tool_executor,
            max_iterations=5,
        )

        return {
            "knowledge_result": result["content"],
            "action": action,
            "tool_calls": result["tool_results"],
            "iterations": result["iterations"],
        }
