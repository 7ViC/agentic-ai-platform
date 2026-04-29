"""
Data Retrieval Agent — Fetches, transforms, and summarizes enterprise data.
"""

import json
from typing import Any, Dict

import structlog

from app.agents.base import BaseAgent

logger = structlog.get_logger(__name__)


class DataRetrievalAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            name="DataRetrievalAgent",
            description="Enterprise data retrieval, transformation, and summarization",
            capabilities=[
                "Query databases using natural language",
                "Retrieve and aggregate data from multiple sources",
                "Transform and summarize datasets",
                "Generate data-driven insights",
                "Cache frequently accessed data patterns",
            ],
            tool_categories=["data", "knowledge", "users"],
        )

    async def plan(self, task_id: str, instruction: str, context: Dict[str, Any]) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""Plan a data retrieval strategy for this request.

Request: {instruction}
Context: {json.dumps(context, default=str)}

Respond in JSON:
{{
    "data_sources": ["source1", "source2"],
    "queries": ["query description 1"],
    "transformations": ["transformation 1"],
    "output_format": "summary|table|report",
    "caching_strategy": "none|short_term|long_term"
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
                "data_sources": ["default"],
                "queries": [instruction],
                "transformations": [],
                "output_format": "summary",
            }

    async def execute(
        self, task_id: str, instruction: str, context: Dict[str, Any], plan: Dict[str, Any]
    ) -> Any:
        tools = self.get_tools()

        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": f"""Execute the data retrieval plan.

Request: {instruction}
Plan: {json.dumps(plan, default=str)}

Steps:
1. Query the identified data sources
2. Apply any needed transformations
3. Summarize findings in the requested format

Provide a structured summary of retrieved data.""",
            },
        ]

        result = await self.llm.complete_with_tools(
            messages=messages,
            tools=tools,
            tool_executor=self.tool_executor,
            max_iterations=5,
        )

        return {
            "data_summary": result["content"],
            "tool_calls": result["tool_results"],
            "iterations": result["iterations"],
            "sources_queried": plan.get("data_sources", []),
        }
