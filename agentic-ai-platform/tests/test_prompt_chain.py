"""
Tests for the prompt chaining engine.
Covers: sequential chains, transforms, conditionals, parallel steps.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.memory import MemoryStore
from app.core.prompt_chain import ChainStep, ChainStepType, PromptChain


def _make_mock_llm(responses):
    """Create a mock LLM that returns sequential responses."""
    llm = MagicMock()
    side_effects = []
    for resp in responses:
        side_effects.append({
            "content": resp,
            "tool_calls": None,
            "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            "finish_reason": "stop",
            "latency_ms": 50,
        })
    llm.complete = AsyncMock(side_effect=side_effects)
    return llm


@pytest.mark.asyncio
async def test_chain_single_llm_step():
    memory = MemoryStore()
    llm = _make_mock_llm(["Classification: infrastructure, Priority: high"])

    chain = PromptChain(llm=llm, memory=memory, task_id="t1", agent_name="TestAgent")
    chain.add_llm_step(
        name="classify",
        prompt_template="Classify this ticket: {instruction}",
        output_key="classification",
    )

    result = await chain.execute(initial_context={"instruction": "Server down"})

    assert result.success is True
    assert "classification" in result.outputs
    assert "infrastructure" in result.outputs["classification"]
    assert len(result.steps_executed) == 1
    assert result.steps_executed[0] == "classify"


@pytest.mark.asyncio
async def test_chain_multi_step_sequential():
    memory = MemoryStore()
    llm = _make_mock_llm([
        "Category: network issue",
        "Resolution: restart the firewall and flush DNS",
    ])

    chain = PromptChain(llm=llm, memory=memory, task_id="t2", agent_name="TestAgent")
    chain.add_llm_step(
        name="analyze",
        prompt_template="Analyze: {instruction}",
        output_key="analysis",
    )
    chain.add_llm_step(
        name="resolve",
        prompt_template="Based on analysis: {analysis}, provide resolution for: {instruction}",
        output_key="resolution",
    )

    result = await chain.execute(initial_context={"instruction": "VPN not connecting"})

    assert result.success is True
    assert len(result.steps_executed) == 2
    assert "analysis" in result.outputs
    assert "resolution" in result.outputs
    assert "restart the firewall" in result.outputs["resolution"]


@pytest.mark.asyncio
async def test_chain_transform_step():
    memory = MemoryStore()
    llm = _make_mock_llm(["raw data output"])

    chain = PromptChain(llm=llm, memory=memory, task_id="t3", agent_name="TestAgent")
    chain.add_llm_step(
        name="fetch",
        prompt_template="Fetch data for: {query}",
        output_key="raw_data",
    )
    chain.add_transform_step(
        name="transform",
        transform_fn=lambda ctx: {"processed": ctx["raw_data"].upper(), "length": len(ctx["raw_data"])},
        output_key="processed_data",
    )

    result = await chain.execute(initial_context={"query": "revenue Q3"})

    assert result.success is True
    assert len(result.steps_executed) == 2
    assert result.outputs["processed_data"]["processed"] == "RAW DATA OUTPUT"
    assert result.outputs["processed_data"]["length"] == 15


@pytest.mark.asyncio
async def test_chain_conditional_step_true():
    memory = MemoryStore()
    llm = _make_mock_llm(["Escalation required: notify manager"])

    chain = PromptChain(llm=llm, memory=memory, task_id="t4", agent_name="TestAgent")
    chain.add_step(ChainStep(
        name="escalate",
        step_type=ChainStepType.CONDITIONAL,
        prompt_template="Escalate issue: {instruction}",
        condition=lambda ctx: ctx.get("priority") == "critical",
        output_key="escalation",
    ))

    result = await chain.execute(initial_context={"instruction": "Server down", "priority": "critical"})

    assert result.success is True
    assert "escalation" in result.outputs
    assert result.outputs["escalation"] is not None


@pytest.mark.asyncio
async def test_chain_conditional_step_false():
    memory = MemoryStore()
    llm = _make_mock_llm([])  # Should never be called

    chain = PromptChain(llm=llm, memory=memory, task_id="t5", agent_name="TestAgent")
    chain.add_step(ChainStep(
        name="escalate",
        step_type=ChainStepType.CONDITIONAL,
        prompt_template="Escalate issue: {instruction}",
        condition=lambda ctx: ctx.get("priority") == "critical",
        output_key="escalation",
    ))

    result = await chain.execute(initial_context={"instruction": "Minor typo", "priority": "low"})

    assert result.success is True
    assert result.outputs["escalation"] is None
    llm.complete.assert_not_called()


@pytest.mark.asyncio
async def test_chain_parallel_step():
    memory = MemoryStore()
    llm = _make_mock_llm(["result A", "result B"])

    chain = PromptChain(llm=llm, memory=memory, task_id="t6", agent_name="TestAgent")
    chain.add_step(ChainStep(
        name="parallel_search",
        step_type=ChainStepType.PARALLEL,
        parallel_steps=[
            ChainStep(
                name="search_kb",
                step_type=ChainStepType.LLM_CALL,
                prompt_template="Search KB for: {query}",
                output_key="kb_result",
            ),
            ChainStep(
                name="search_tickets",
                step_type=ChainStepType.LLM_CALL,
                prompt_template="Search tickets for: {query}",
                output_key="ticket_result",
            ),
        ],
        output_key="parallel_results",
    ))

    result = await chain.execute(initial_context={"query": "login issue"})

    assert result.success is True
    assert "parallel_results" in result.outputs
    assert len(result.outputs["parallel_results"]) == 2


@pytest.mark.asyncio
async def test_chain_empty_parallel_steps():
    memory = MemoryStore()
    llm = _make_mock_llm([])

    chain = PromptChain(llm=llm, memory=memory, task_id="t7", agent_name="TestAgent")
    chain.add_step(ChainStep(
        name="empty_parallel",
        step_type=ChainStepType.PARALLEL,
        parallel_steps=None,
        output_key="results",
    ))

    result = await chain.execute({})
    assert result.success is True
    assert result.outputs["results"] == []


@pytest.mark.asyncio
async def test_chain_step_failure_stops_chain():
    memory = MemoryStore()
    llm = MagicMock()
    llm.complete = AsyncMock(side_effect=Exception("LLM API error"))

    chain = PromptChain(llm=llm, memory=memory, task_id="t8", agent_name="TestAgent")
    chain.add_llm_step(name="failing_step", prompt_template="Do something: {x}", output_key="result")
    chain.add_llm_step(name="never_reached", prompt_template="This won't run: {x}", output_key="r2")

    result = await chain.execute(initial_context={"x": "test"})

    assert result.success is False
    assert len(result.errors) == 1
    assert "failing_step" in result.errors[0]
    assert len(result.steps_executed) == 0


@pytest.mark.asyncio
async def test_chain_memory_integration():
    """Verify that chain steps store results in the memory store."""
    memory = MemoryStore()
    llm = _make_mock_llm(["step 1 output"])

    chain = PromptChain(llm=llm, memory=memory, task_id="mem-test", agent_name="MemAgent")
    chain.add_llm_step(name="first", prompt_template="Do: {task}", output_key="first_result")

    await chain.execute(initial_context={"task": "something"})

    # Check memory was stored
    entries = await memory.recall(task_id="mem-test")
    keys = [e.key for e in entries]
    assert "chain_first" in keys


@pytest.mark.asyncio
async def test_chain_transform_step_no_function_raises():
    memory = MemoryStore()
    llm = _make_mock_llm([])

    chain = PromptChain(llm=llm, memory=memory, task_id="t9", agent_name="TestAgent")
    chain.add_step(ChainStep(
        name="bad_transform",
        step_type=ChainStepType.TRANSFORM,
        transform_fn=None,
        output_key="result",
    ))

    result = await chain.execute({})
    assert result.success is False
    assert "bad_transform" in result.errors[0]
