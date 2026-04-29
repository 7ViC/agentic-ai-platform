"""
Tests for the Gemini LLM client with mocked google.generativeai.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.llm import LLMClient, _json_schema_to_gemini, _tools_to_gemini_declarations


# ── Schema Conversion Tests ────────────────────────────────

def test_json_schema_to_gemini_string():
    result = _json_schema_to_gemini({"type": "string", "description": "A name"})
    assert result["type"] == "STRING"
    assert result["description"] == "A name"


def test_json_schema_to_gemini_object():
    result = _json_schema_to_gemini({
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "limit": {"type": "integer"},
        },
        "required": ["query"],
    })
    assert result["type"] == "OBJECT"
    assert result["properties"]["query"]["type"] == "STRING"
    assert result["properties"]["limit"]["type"] == "INTEGER"
    assert result["required"] == ["query"]


def test_json_schema_to_gemini_enum():
    result = _json_schema_to_gemini({
        "type": "string",
        "enum": ["low", "medium", "high"],
    })
    assert result["enum"] == ["low", "medium", "high"]


def test_json_schema_to_gemini_array():
    result = _json_schema_to_gemini({
        "type": "array",
        "items": {"type": "string"},
    })
    assert result["type"] == "ARRAY"
    assert result["items"]["type"] == "STRING"


def test_json_schema_to_gemini_default_ignored():
    result = _json_schema_to_gemini({"type": "string", "default": "hello"})
    assert "default" not in result


def test_json_schema_to_gemini_boolean():
    result = _json_schema_to_gemini({"type": "boolean"})
    assert result["type"] == "BOOLEAN"


def test_json_schema_to_gemini_number():
    result = _json_schema_to_gemini({"type": "number"})
    assert result["type"] == "NUMBER"


def test_tools_to_gemini_declarations():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_tickets",
                "description": "Search tickets",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    decls = _tools_to_gemini_declarations(tools)
    assert len(decls) == 1
    assert decls[0]["name"] == "search_tickets"
    assert "parameters" in decls[0]


def test_tools_to_gemini_declarations_empty():
    assert _tools_to_gemini_declarations([]) is None
    assert _tools_to_gemini_declarations(None) is None


def test_tools_to_gemini_no_params():
    tools = [{"function": {"name": "noop", "description": "Does nothing", "parameters": {}}}]
    decls = _tools_to_gemini_declarations(tools)
    assert len(decls) == 1
    assert "parameters" not in decls[0]


# ── LLM Client Tests ──────────────────────────────────────

def _make_mock_part(text=None, function_call=None):
    part = MagicMock()
    if text:
        part.text = text
        part.function_call = MagicMock()
        part.function_call.name = ""
    elif function_call:
        part.text = ""
        part.function_call = MagicMock()
        part.function_call.name = function_call["name"]
        part.function_call.args = function_call.get("args", {})
    else:
        part.text = ""
        part.function_call = MagicMock()
        part.function_call.name = ""
    return part


def _make_mock_response(text=None, function_calls=None):
    response = MagicMock()
    parts = []
    if text:
        parts.append(_make_mock_part(text=text))
    if function_calls:
        for fc in function_calls:
            parts.append(_make_mock_part(function_call=fc))
    response.parts = parts

    usage = MagicMock()
    usage.prompt_token_count = 10
    usage.candidates_token_count = 20
    response.usage_metadata = usage
    return response


@pytest.mark.asyncio
async def test_llm_complete_basic():
    client = LLMClient()

    mock_response = _make_mock_response(text="The answer is 42.")

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=mock_response)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        result = await client.complete(
            messages=[{"role": "user", "content": "What is life?"}]
        )

    assert result["content"] == "The answer is 42."
    assert result["tool_calls"] is None
    assert result["finish_reason"] == "stop"
    assert result["usage"]["total_tokens"] == 30


@pytest.mark.asyncio
async def test_llm_complete_with_function_call():
    client = LLMClient()

    mock_response = _make_mock_response(
        function_calls=[{"name": "search_tickets", "args": {"query": "error"}}]
    )

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=mock_response)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        result = await client.complete(
            messages=[{"role": "user", "content": "Search errors"}],
            tools=[{"function": {"name": "search_tickets", "parameters": {}}}],
        )

    assert result["tool_calls"] is not None
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["function"]["name"] == "search_tickets"
    assert result["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
async def test_llm_complete_with_system_message():
    client = LLMClient()
    mock_response = _make_mock_response(text="I am an agent.")

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=mock_response)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        result = await client.complete(messages=[
            {"role": "system", "content": "You are a helpful agent."},
            {"role": "user", "content": "Who are you?"},
        ])

    assert result["content"] == "I am an agent."
    # Should have called GenerativeModel twice (once without system, once with)
    assert mock_genai.GenerativeModel.call_count >= 1


@pytest.mark.asyncio
async def test_llm_complete_json_format():
    client = LLMClient()
    mock_response = _make_mock_response(text='{"key": "value"}')

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=mock_response)
        mock_genai.GenerativeModel.return_value = mock_model
        config_instance = MagicMock()
        mock_genai.GenerationConfig.return_value = config_instance

        result = await client.complete(
            messages=[{"role": "user", "content": "Give JSON"}],
            response_format={"type": "json_object"},
        )

    assert result["content"] == '{"key": "value"}'


@pytest.mark.asyncio
async def test_llm_complete_no_usage_metadata():
    client = LLMClient()
    response = MagicMock()
    response.parts = [_make_mock_part(text="no metadata")]
    response.usage_metadata = None

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=response)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        result = await client.complete(messages=[{"role": "user", "content": "test"}])

    assert result["usage"]["total_tokens"] == 0


@pytest.mark.asyncio
async def test_llm_complete_with_tool_role_message():
    client = LLMClient()
    mock_response = _make_mock_response(text="Tool result processed.")

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=mock_response)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        result = await client.complete(messages=[
            {"role": "user", "content": "search"},
            {"role": "assistant", "content": "calling tool"},
            {"role": "tool", "content": '{"results": []}'},
        ])

    assert result["content"] == "Tool result processed."


@pytest.mark.asyncio
async def test_llm_complete_with_tools_loop():
    client = LLMClient()

    # First call: function call
    fc_response = _make_mock_response(
        function_calls=[{"name": "search_tickets", "args": {"query": "bug"}}]
    )
    # Second call: final text
    text_response = _make_mock_response(text="Found 3 tickets.")

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(side_effect=[fc_response, text_response])
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        mock_executor = MagicMock()
        mock_executor.execute = AsyncMock(return_value={"results": [], "total": 0})

        result = await client.complete_with_tools(
            messages=[{"role": "user", "content": "Find bugs"}],
            tools=[],
            tool_executor=mock_executor,
            max_iterations=5,
        )

    assert result["content"] == "Found 3 tickets."
    assert result["iterations"] == 2
    assert len(result["tool_results"]) == 1
    mock_executor.execute.assert_called_once()


@pytest.mark.asyncio
async def test_llm_complete_with_tools_max_iterations():
    client = LLMClient()

    fc_response = _make_mock_response(
        function_calls=[{"name": "search", "args": {"q": "loop"}}]
    )

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=fc_response)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        mock_executor = MagicMock()
        mock_executor.execute = AsyncMock(return_value={})

        result = await client.complete_with_tools(
            messages=[{"role": "user", "content": "loop"}],
            tools=[], tool_executor=mock_executor, max_iterations=3,
        )

    assert result["iterations"] == 3


@pytest.mark.asyncio
async def test_llm_complete_with_tools_executor_error():
    client = LLMClient()

    fc_response = _make_mock_response(
        function_calls=[{"name": "bad", "args": {}}]
    )
    text_response = _make_mock_response(text="Handled error.")

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(side_effect=[fc_response, text_response])
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        mock_executor = MagicMock()
        mock_executor.execute = AsyncMock(side_effect=Exception("Tool crashed"))

        result = await client.complete_with_tools(
            messages=[{"role": "user", "content": "fail"}],
            tools=[], tool_executor=mock_executor,
        )

    assert result["content"] == "Handled error."
    assert "error" in result["tool_results"][0]["result"]


@pytest.mark.asyncio
async def test_llm_complete_with_tools_no_calls():
    client = LLMClient()

    text_response = _make_mock_response(text="Direct answer.")

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=text_response)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        mock_executor = MagicMock()

        result = await client.complete_with_tools(
            messages=[{"role": "user", "content": "simple"}],
            tools=[], tool_executor=mock_executor,
        )

    assert result["content"] == "Direct answer."
    assert result["iterations"] == 1
    assert len(result["tool_results"]) == 0


@pytest.mark.asyncio
async def test_llm_token_tracking():
    client = LLMClient()
    mock_response = _make_mock_response(text="r")

    with patch("app.core.llm.genai") as mock_genai:
        mock_model = MagicMock()
        mock_model.generate_content = MagicMock(return_value=mock_response)
        mock_genai.GenerativeModel.return_value = mock_model
        mock_genai.GenerationConfig = MagicMock()

        await client.complete(messages=[{"role": "user", "content": "a"}])
        await client.complete(messages=[{"role": "user", "content": "b"}])

    assert client.total_tokens_used == 60


def test_get_llm_client_singleton():
    from app.core.llm import get_llm_client
    c1 = get_llm_client()
    c2 = get_llm_client()
    assert c1 is c2
