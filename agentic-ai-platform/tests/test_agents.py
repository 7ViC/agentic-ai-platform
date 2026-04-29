"""
Tests for the agent framework and orchestrator.
These test agent initialization, info, and orchestrator routing
without requiring an actual LLM API key.
"""

import pytest

from app.agents.approval_agent import ApprovalAgent
from app.agents.data_retrieval_agent import DataRetrievalAgent
from app.agents.knowledge_agent import KnowledgeAgent
from app.agents.orchestrator import Orchestrator
from app.agents.ticket_agent import TicketAgent


# ── Agent Initialization Tests ─────────────────────────────

def test_ticket_agent_init():
    agent = TicketAgent()
    assert agent.name == "TicketAgent"
    assert len(agent.capabilities) > 0
    assert "tickets" in agent.tool_categories
    assert agent.tasks_completed == 0


def test_data_retrieval_agent_init():
    agent = DataRetrievalAgent()
    assert agent.name == "DataRetrievalAgent"
    assert "data" in agent.tool_categories


def test_approval_agent_init():
    agent = ApprovalAgent()
    assert agent.name == "ApprovalAgent"
    assert "approvals" in agent.tool_categories


def test_knowledge_agent_init():
    agent = KnowledgeAgent()
    assert agent.name == "KnowledgeAgent"
    assert "knowledge" in agent.tool_categories


# ── Agent Info Tests ───────────────────────────────────────

def test_agent_info_structure():
    agent = TicketAgent()
    info = agent.info()

    assert "name" in info
    assert "description" in info
    assert "capabilities" in info
    assert "tool_categories" in info
    assert "tasks_completed" in info
    assert isinstance(info["capabilities"], list)


def test_agent_system_prompt():
    agent = TicketAgent()
    prompt = agent.system_prompt
    assert "TicketAgent" in prompt
    assert "RULES" in prompt


def test_agent_tools():
    agent = TicketAgent()
    tools = agent.get_tools()
    assert isinstance(tools, list)
    assert len(tools) > 0
    # Each tool should have the OpenAI function schema
    for tool in tools:
        assert tool["type"] == "function"
        assert "function" in tool
        assert "name" in tool["function"]


# ── Orchestrator Tests ─────────────────────────────────────

def test_orchestrator_init():
    orchestrator = Orchestrator()
    assert len(orchestrator.agents) == 4
    assert "TicketAgent" in orchestrator.agents
    assert "DataRetrievalAgent" in orchestrator.agents
    assert "ApprovalAgent" in orchestrator.agents
    assert "KnowledgeAgent" in orchestrator.agents


def test_orchestrator_agent_info():
    orchestrator = Orchestrator()
    info = orchestrator.get_agent_info()
    assert len(info) == 4

    names = {a["name"] for a in info}
    assert names == {"TicketAgent", "DataRetrievalAgent", "ApprovalAgent", "KnowledgeAgent"}


def test_orchestrator_guess_agent():
    orchestrator = Orchestrator()

    assert orchestrator._guess_agent("Resolve the login bug") == "TicketAgent"
    assert orchestrator._guess_agent("Fetch Q3 revenue data") == "DataRetrievalAgent"
    assert orchestrator._guess_agent("Approve the budget request") == "ApprovalAgent"
    assert orchestrator._guess_agent("Find knowledge articles about VPN") == "KnowledgeAgent"
    # Fallback
    assert orchestrator._guess_agent("Do something random") == "TicketAgent"


def test_orchestrator_system_prompt():
    orchestrator = Orchestrator()
    prompt = orchestrator.system_prompt

    assert "Orchestrator" in prompt
    assert "TicketAgent" in prompt
    assert "DataRetrievalAgent" in prompt
    assert "ApprovalAgent" in prompt
    assert "KnowledgeAgent" in prompt
    assert "AVAILABLE AGENTS" in prompt
