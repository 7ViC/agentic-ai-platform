"""
Tests for agent lifecycle (plan→execute→reflect) and orchestrator execution.
All LLM calls are mocked.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.approval_agent import ApprovalAgent
from app.agents.base import AgentResult, BaseAgent
from app.agents.data_retrieval_agent import DataRetrievalAgent
from app.agents.knowledge_agent import KnowledgeAgent
from app.agents.orchestrator import Orchestrator
from app.agents.ticket_agent import TicketAgent


def _mock_llm_complete(content, is_json=False):
    """Create a mock for llm.complete that returns the given content."""
    return AsyncMock(return_value={
        "content": json.dumps(content) if is_json else content,
        "tool_calls": None,
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        "finish_reason": "stop",
        "latency_ms": 50,
    })


def _mock_llm_complete_with_tools(content):
    """Create a mock for llm.complete_with_tools."""
    return AsyncMock(return_value={
        "content": content,
        "tool_results": [{"tool": "search_tickets", "args": {}, "result": "{}"}],
        "iterations": 2,
        "usage": {"total_tokens": 50},
    })


# ── TicketAgent Lifecycle ──────────────────────────────────

@pytest.mark.asyncio
async def test_ticket_agent_plan():
    agent = TicketAgent()
    plan_data = {
        "classification": {"category": "infrastructure", "priority": "critical", "complexity": "moderate"},
        "diagnosis_steps": ["Check logs", "Run diagnostics"],
        "resolution_strategy": "Restart service",
        "requires_escalation": False,
        "estimated_time_minutes": 10,
    }
    agent.llm.complete = _mock_llm_complete(plan_data, is_json=True)

    plan = await agent.plan("task-1", "Server is down", {})

    assert plan["classification"]["priority"] == "critical"
    assert len(plan["diagnosis_steps"]) == 2


@pytest.mark.asyncio
async def test_ticket_agent_plan_fallback():
    """Test fallback when LLM returns invalid JSON."""
    agent = TicketAgent()
    agent.llm.complete = _mock_llm_complete("not valid json")

    plan = await agent.plan("task-2", "Some issue", {})

    assert plan["classification"]["category"] == "general"
    assert plan["classification"]["priority"] == "medium"


@pytest.mark.asyncio
async def test_ticket_agent_execute():
    agent = TicketAgent()
    agent.llm.complete_with_tools = _mock_llm_complete_with_tools(
        "Issue resolved: restarted the database connection pool."
    )

    result = await agent.execute(
        "task-3", "DB timeout", {},
        {"classification": {"priority": "high"}, "estimated_iterations": 3}
    )

    assert "resolution" in result
    assert "restarted" in result["resolution"]
    assert result["iterations"] == 2


@pytest.mark.asyncio
async def test_ticket_agent_reflect_success():
    agent = TicketAgent()
    result = {"resolution": "Fixed it", "tool_calls": [1, 2], "iterations": 2}
    reflection = await agent.reflect("task-4", result)

    assert reflection["quality"] == "good"
    assert reflection["needs_retry"] is False


@pytest.mark.asyncio
async def test_ticket_agent_reflect_failure():
    agent = TicketAgent()
    reflection = await agent.reflect("task-5", None)
    assert reflection["quality"] == "poor"
    assert reflection["needs_retry"] is True

    reflection2 = await agent.reflect("task-6", {"resolution": None})
    assert reflection2["needs_retry"] is True


@pytest.mark.asyncio
async def test_ticket_agent_full_run():
    """Test complete plan→execute→reflect lifecycle."""
    agent = TicketAgent()

    plan_data = {
        "classification": {"category": "network", "priority": "high", "complexity": "simple"},
        "diagnosis_steps": ["Check connectivity"],
        "resolution_strategy": "Restart VPN",
        "requires_escalation": False,
    }
    agent.llm.complete = _mock_llm_complete(plan_data, is_json=True)
    agent.llm.complete_with_tools = _mock_llm_complete_with_tools("VPN restarted successfully.")

    result = await agent.run("task-run-1", "VPN is down", {"env": "prod"})

    assert result.success is True
    assert result.agent_name == "TicketAgent"
    assert result.output is not None
    assert result.execution_time_ms > 0
    assert "plan" in result.metadata
    assert "reflection" in result.metadata
    assert agent.tasks_completed == 1


# ── DataRetrievalAgent ─────────────────────────────────────

@pytest.mark.asyncio
async def test_data_retrieval_agent_plan():
    agent = DataRetrievalAgent()
    plan_data = {
        "data_sources": ["sales_db", "analytics"],
        "queries": ["Get Q3 revenue by region"],
        "transformations": ["aggregate by region"],
        "output_format": "table",
    }
    agent.llm.complete = _mock_llm_complete(plan_data, is_json=True)
    plan = await agent.plan("dr-1", "Get Q3 revenue data", {})
    assert "sales_db" in plan["data_sources"]


@pytest.mark.asyncio
async def test_data_retrieval_agent_plan_fallback():
    agent = DataRetrievalAgent()
    agent.llm.complete = _mock_llm_complete("invalid json response")
    plan = await agent.plan("dr-2", "Get data", {})
    assert plan["data_sources"] == ["default"]
    assert plan["output_format"] == "summary"


@pytest.mark.asyncio
async def test_data_retrieval_agent_execute():
    agent = DataRetrievalAgent()
    agent.llm.complete_with_tools = _mock_llm_complete_with_tools(
        "Revenue summary: NA $5M, EMEA $3M, APAC $2M"
    )
    result = await agent.execute("dr-3", "Revenue data", {}, {"data_sources": ["sales_db"]})
    assert "data_summary" in result
    assert "Revenue" in result["data_summary"]


# ── ApprovalAgent ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_approval_agent_plan():
    agent = ApprovalAgent()
    plan_data = {
        "request_type": "software_purchase",
        "risk_level": "medium",
        "policy_check_needed": True,
        "auto_approve_eligible": False,
        "approval_chain": ["manager", "director"],
        "escalation_trigger": None,
        "estimated_approval_time_hours": 48,
    }
    agent.llm.complete = _mock_llm_complete(plan_data, is_json=True)
    plan = await agent.plan("ap-1", "Approve Datadog license $24k", {})
    assert plan["risk_level"] == "medium"
    assert len(plan["approval_chain"]) == 2


@pytest.mark.asyncio
async def test_approval_agent_plan_fallback():
    agent = ApprovalAgent()
    agent.llm.complete = _mock_llm_complete("bad json")
    plan = await agent.plan("ap-2", "Something", {})
    assert plan["risk_level"] == "medium"
    assert plan["policy_check_needed"] is True


@pytest.mark.asyncio
async def test_approval_agent_execute():
    agent = ApprovalAgent()
    agent.llm.complete_with_tools = _mock_llm_complete_with_tools(
        "Routed to manager for approval. ETA: 24 hours."
    )
    result = await agent.execute("ap-3", "Approve purchase", {}, {"approval_chain": ["manager"]})
    assert "routing_result" in result
    assert "manager" in result["routing_result"]


# ── KnowledgeAgent ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_knowledge_agent_plan():
    agent = KnowledgeAgent()
    plan_data = {
        "action": "search",
        "search_queries": ["VPN troubleshooting"],
        "categories": ["networking"],
        "content_type": "runbook",
        "quality_check": True,
    }
    agent.llm.complete = _mock_llm_complete(plan_data, is_json=True)
    plan = await agent.plan("kb-1", "Find VPN guides", {})
    assert plan["action"] == "search"


@pytest.mark.asyncio
async def test_knowledge_agent_plan_fallback():
    agent = KnowledgeAgent()
    agent.llm.complete = _mock_llm_complete("not json")
    plan = await agent.plan("kb-2", "Find articles", {})
    assert plan["action"] == "search"


@pytest.mark.asyncio
async def test_knowledge_agent_execute_search():
    agent = KnowledgeAgent()
    agent.llm.complete_with_tools = _mock_llm_complete_with_tools(
        "Found 3 articles about VPN troubleshooting."
    )
    result = await agent.execute("kb-3", "VPN guides", {}, {"action": "search"})
    assert result["action"] == "search"
    assert "knowledge_result" in result


@pytest.mark.asyncio
async def test_knowledge_agent_execute_create():
    agent = KnowledgeAgent()
    agent.llm.complete_with_tools = _mock_llm_complete_with_tools(
        "Created new article: SSH Key Rotation Guide"
    )
    result = await agent.execute("kb-4", "Create SSH guide", {}, {"action": "create"})
    assert result["action"] == "create"


@pytest.mark.asyncio
async def test_knowledge_agent_execute_other_action():
    agent = KnowledgeAgent()
    agent.llm.complete_with_tools = _mock_llm_complete_with_tools("Gap analysis complete")
    result = await agent.execute("kb-5", "Analyze gaps", {}, {"action": "gap_analysis"})
    assert result["action"] == "gap_analysis"


# ── BaseAgent Error Handling ───────────────────────────────

@pytest.mark.asyncio
async def test_agent_run_catches_exception():
    agent = TicketAgent()
    agent.llm.complete = AsyncMock(side_effect=Exception("LLM API down"))

    result = await agent.run("err-1", "Something", {})

    assert result.success is False
    assert result.error == "LLM API down"
    assert result.agent_name == "TicketAgent"
    assert result.execution_time_ms > 0


# ── AgentResult ────────────────────────────────────────────

def test_agent_result_to_dict():
    r = AgentResult(
        success=True,
        output={"data": "value"},
        agent_name="TestAgent",
        task_id="t1",
        iterations=3,
        execution_time_ms=150.5,
        tool_calls=[{"tool": "x"}],
        error=None,
        metadata={"key": "val"},
    )
    d = r.to_dict()
    assert d["success"] is True
    assert d["agent_name"] == "TestAgent"
    assert d["tool_calls_count"] == 1
    assert d["metadata"] == {"key": "val"}


# ── Orchestrator Execution ─────────────────────────────────

@pytest.mark.asyncio
async def test_orchestrator_process_single_agent():
    orchestrator = Orchestrator()

    # Mock decompose to route to a single agent
    plan = {
        "analysis": "Simple ticket resolution task",
        "steps": [
            {"step_id": 1, "agent": "TicketAgent", "instruction": "Fix the bug", "depends_on": [], "context_keys": []}
        ],
        "parallel_groups": [[1]],
    }
    orchestrator.llm.complete = _mock_llm_complete(plan, is_json=True)

    # Mock the agent's run
    mock_result = AgentResult(success=True, output={"resolution": "Fixed"}, agent_name="TicketAgent", task_id="t1")
    orchestrator.agents["TicketAgent"].run = AsyncMock(return_value=mock_result)

    # Mock synthesis
    synthesis_mock = _mock_llm_complete("The bug has been fixed successfully.")
    # complete is called for decompose, then synthesize
    orchestrator.llm.complete = AsyncMock(side_effect=[
        # decompose call
        {"content": json.dumps(plan), "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
        # synthesize call
        {"content": "The bug has been fixed successfully.", "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
    ])

    result = await orchestrator.process("Fix the login bug", {})

    assert result["status"] == "completed"
    assert "TicketAgent" in result["agents_used"]
    assert result["synthesis"] == "The bug has been fixed successfully."
    assert result["task_id"] is not None
    assert result["execution_time_ms"] > 0


@pytest.mark.asyncio
async def test_orchestrator_process_multi_agent_parallel():
    orchestrator = Orchestrator()

    plan = {
        "analysis": "Multi-step task requiring ticket resolution and knowledge search",
        "steps": [
            {"step_id": 1, "agent": "TicketAgent", "instruction": "Resolve the issue", "depends_on": [], "context_keys": []},
            {"step_id": 2, "agent": "KnowledgeAgent", "instruction": "Find related docs", "depends_on": [], "context_keys": []},
        ],
        "parallel_groups": [[1, 2]],
    }

    orchestrator.llm.complete = AsyncMock(side_effect=[
        {"content": json.dumps(plan), "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
        {"content": "Both tasks completed: issue resolved and docs found.", "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
    ])

    # Mock both agents
    orchestrator.agents["TicketAgent"].run = AsyncMock(
        return_value=AgentResult(success=True, output={"resolution": "Fixed"}, agent_name="TicketAgent", task_id="t1")
    )
    orchestrator.agents["KnowledgeAgent"].run = AsyncMock(
        return_value=AgentResult(success=True, output={"articles": ["doc1"]}, agent_name="KnowledgeAgent", task_id="t1")
    )

    result = await orchestrator.process("Fix bug and find docs")

    assert result["status"] == "completed"
    assert len(result["agent_results"]) == 2
    agents_used = set(result["agents_used"])
    assert "TicketAgent" in agents_used
    assert "KnowledgeAgent" in agents_used


@pytest.mark.asyncio
async def test_orchestrator_process_sequential_with_dependencies():
    orchestrator = Orchestrator()

    plan = {
        "analysis": "Sequential: first get data, then approve based on data",
        "steps": [
            {"step_id": 1, "agent": "DataRetrievalAgent", "instruction": "Get cost data", "depends_on": [], "context_keys": []},
            {"step_id": 2, "agent": "ApprovalAgent", "instruction": "Approve based on cost", "depends_on": [1], "context_keys": []},
        ],
        "parallel_groups": [[1], [2]],
    }

    orchestrator.llm.complete = AsyncMock(side_effect=[
        {"content": json.dumps(plan), "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
        {"content": "Data retrieved and approval routed.", "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
    ])

    orchestrator.agents["DataRetrievalAgent"].run = AsyncMock(
        return_value=AgentResult(success=True, output={"cost": "$5000"}, agent_name="DataRetrievalAgent", task_id="t1")
    )
    orchestrator.agents["ApprovalAgent"].run = AsyncMock(
        return_value=AgentResult(success=True, output={"approved": True}, agent_name="ApprovalAgent", task_id="t1")
    )

    result = await orchestrator.process("Get cost data and approve")

    assert result["status"] == "completed"
    assert len(result["agent_results"]) == 2
    # ApprovalAgent should have received context from DataRetrievalAgent
    approval_call_args = orchestrator.agents["ApprovalAgent"].run.call_args
    context = approval_call_args[1].get("context", approval_call_args.kwargs.get("context", {}))
    assert "step_1_result" in context


@pytest.mark.asyncio
async def test_orchestrator_fallback_on_invalid_plan():
    orchestrator = Orchestrator()

    # LLM returns invalid JSON → should fallback to single-agent plan
    orchestrator.llm.complete = AsyncMock(side_effect=[
        {"content": "not valid json at all", "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
        {"content": "Task completed via fallback.", "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
    ])

    orchestrator.agents["TicketAgent"].run = AsyncMock(
        return_value=AgentResult(success=True, output={"done": True}, agent_name="TicketAgent", task_id="t1")
    )

    result = await orchestrator.process("Fix the error in production")

    assert result["status"] == "completed"
    assert "TicketAgent" in result["agents_used"]


@pytest.mark.asyncio
async def test_orchestrator_handles_unknown_agent():
    orchestrator = Orchestrator()

    plan = {
        "analysis": "Route to nonexistent agent",
        "steps": [
            {"step_id": 1, "agent": "NonExistentAgent", "instruction": "Do something", "depends_on": [], "context_keys": []}
        ],
        "parallel_groups": [[1]],
    }

    orchestrator.llm.complete = AsyncMock(side_effect=[
        {"content": json.dumps(plan), "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
        {"content": "Agent not found, task failed.", "tool_calls": None, "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, "finish_reason": "stop", "latency_ms": 50},
    ])

    result = await orchestrator.process("Route to unknown agent")

    assert result["status"] == "completed"
    # The agent result should show failure
    agent_results = result["agent_results"]
    assert len(agent_results) == 1
    assert agent_results[0]["success"] is False
    assert "not found" in agent_results[0]["error"]


@pytest.mark.asyncio
async def test_orchestrator_process_exception():
    orchestrator = Orchestrator()
    orchestrator.llm.complete = AsyncMock(side_effect=Exception("Total LLM failure"))

    result = await orchestrator.process("Do something")

    assert result["status"] == "failed"
    assert "Total LLM failure" in result["error"]
    assert result["execution_time_ms"] > 0
