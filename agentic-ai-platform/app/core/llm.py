"""
LLM client wrapper for Google Gemini API.
Supports function-calling, retry logic, and token tracking.
"""

import asyncio
import json
import time
from typing import Any, Dict, List, Optional

import google.generativeai as genai
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


def _json_schema_to_gemini(schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert an OpenAI-style JSON Schema to Gemini-compatible schema.
    Gemini uses a subset of OpenAPI 3.0 schema.
    """
    TYPE_MAP = {
        "string": "STRING",
        "number": "NUMBER",
        "integer": "INTEGER",
        "boolean": "BOOLEAN",
        "array": "ARRAY",
        "object": "OBJECT",
    }

    result: Dict[str, Any] = {}
    if "type" in schema:
        result["type"] = TYPE_MAP.get(schema["type"], "STRING")

    if "description" in schema:
        result["description"] = schema["description"]

    if "enum" in schema:
        result["enum"] = schema["enum"]

    if "properties" in schema:
        result["properties"] = {
            k: _json_schema_to_gemini(v) for k, v in schema["properties"].items()
        }

    if "required" in schema:
        result["required"] = schema["required"]

    if "items" in schema:
        result["items"] = _json_schema_to_gemini(schema["items"])

    if "default" in schema:
        pass  # Gemini doesn't use defaults in schema

    return result


def _tools_to_gemini_declarations(tools: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """Convert OpenAI-style tool list to Gemini function declarations."""
    if not tools:
        return None

    declarations = []
    for tool in tools:
        func = tool.get("function", tool)
        decl: Dict[str, Any] = {
            "name": func["name"],
            "description": func.get("description", ""),
        }
        params = func.get("parameters", {})
        if params and params.get("properties"):
            decl["parameters"] = _json_schema_to_gemini(params)
        declarations.append(decl)

    return declarations


class LLMClient:
    """Async-compatible Gemini client with tool-calling support."""

    def __init__(self):
        if settings.google_api_key:
            genai.configure(api_key=settings.google_api_key)
        self.model_name = settings.gemini_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self.total_tokens_used = 0
        self._last_call_time: float = 0
        # Rate limit only with a real API key (15 RPM = 4s between calls)
        self._min_call_interval: float = 4.0 if settings.google_api_key else 0.0

    def _get_model(self, tools: Optional[List[Dict[str, Any]]] = None) -> genai.GenerativeModel:
        """Create a GenerativeModel instance, optionally with tools."""
        kwargs: Dict[str, Any] = {}

        if tools:
            declarations = _tools_to_gemini_declarations(tools)
            if declarations:
                kwargs["tools"] = [{"function_declarations": declarations}]

        return genai.GenerativeModel(self.model_name, **kwargs)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=60),
    )
    async def complete(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Send a completion request to Gemini.

        Accepts OpenAI-style messages and tools for compatibility.
        Returns a normalized response dict.
        """
        start = time.monotonic()

        # Rate limiting — respect Gemini free tier (15 RPM)
        elapsed = time.monotonic() - self._last_call_time
        if elapsed < self._min_call_interval:
            await asyncio.sleep(self._min_call_interval - elapsed)
        self._last_call_time = time.monotonic()

        model = self._get_model(tools)

        # Convert messages to Gemini format
        gemini_contents = []
        system_instruction = None

        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")

            if role == "system":
                system_instruction = content
            elif role == "user":
                gemini_contents.append({"role": "user", "parts": [{"text": content}]})
            elif role == "assistant":
                gemini_contents.append({"role": "model", "parts": [{"text": content}]})
            elif role == "tool":
                # Tool result — append as function response
                gemini_contents.append({
                    "role": "user",
                    "parts": [{"text": f"Tool result: {content}"}],
                })

        if system_instruction:
            model = genai.GenerativeModel(
                self.model_name,
                system_instruction=system_instruction,
                **({"tools": [{"function_declarations": _tools_to_gemini_declarations(tools)}]}
                   if tools and _tools_to_gemini_declarations(tools) else {}),
            )

        generation_config = genai.GenerationConfig(
            temperature=temperature or self.temperature,
            max_output_tokens=max_tokens or self.max_tokens,
        )

        if response_format and response_format.get("type") == "json_object":
            generation_config.response_mime_type = "application/json"

        response = model.generate_content(
            gemini_contents,
            generation_config=generation_config,
        )

        latency_ms = (time.monotonic() - start) * 1000

        # Parse token usage
        usage_meta = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage_meta, "prompt_token_count", 0) if usage_meta else 0
        completion_tokens = getattr(usage_meta, "candidates_token_count", 0) if usage_meta else 0
        total_tokens = prompt_tokens + completion_tokens
        self.total_tokens_used += total_tokens

        # Parse response
        content_text = None
        tool_calls = None

        if response.parts:
            for part in response.parts:
                if hasattr(part, "function_call") and part.function_call.name:
                    if tool_calls is None:
                        tool_calls = []
                    fc = part.function_call
                    tool_calls.append({
                        "id": f"call_{fc.name}_{len(tool_calls)}",
                        "function": {
                            "name": fc.name,
                            "arguments": dict(fc.args) if fc.args else {},
                        },
                    })
                elif hasattr(part, "text") and part.text:
                    content_text = (content_text or "") + part.text

        finish_reason = "tool_calls" if tool_calls else "stop"

        result = {
            "content": content_text,
            "tool_calls": tool_calls,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
            "finish_reason": finish_reason,
            "latency_ms": round(latency_ms, 2),
        }

        logger.info(
            "gemini_completion",
            model=self.model_name,
            tokens=total_tokens,
            latency_ms=result["latency_ms"],
            has_tool_calls=tool_calls is not None,
        )

        return result

    async def complete_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: List[Dict[str, Any]],
        tool_executor: Any,
        max_iterations: int = 5,
    ) -> Dict[str, Any]:
        """
        Run an agentic tool-calling loop:
        1. Send messages + tools to Gemini
        2. If Gemini returns function_calls, execute them and append results
        3. Repeat until final text response or max iterations hit
        """
        all_messages = list(messages)
        iterations = 0
        all_tool_results = []

        while iterations < max_iterations:
            iterations += 1

            response = await self.complete(
                messages=all_messages,
                tools=tools,
                temperature=self.temperature,
            )

            # If no tool calls, we have a final answer
            if not response["tool_calls"]:
                return {
                    "content": response["content"],
                    "tool_results": all_tool_results,
                    "iterations": iterations,
                    "usage": response["usage"],
                }

            # Append assistant response
            assistant_content = response["content"] or ""
            all_messages.append({"role": "assistant", "content": assistant_content})

            # Execute each tool call
            for tc in response["tool_calls"]:
                tool_name = tc["function"]["name"]
                tool_args = tc["function"]["arguments"]

                logger.info("tool_call", tool=tool_name, args=tool_args, iteration=iterations)

                try:
                    tool_result = await tool_executor.execute(tool_name, tool_args)
                    result_str = json.dumps(tool_result) if isinstance(tool_result, dict) else str(tool_result)
                except Exception as e:
                    result_str = json.dumps({"error": str(e)})
                    logger.error("tool_execution_error", tool=tool_name, error=str(e))

                all_tool_results.append({
                    "tool": tool_name,
                    "args": tool_args,
                    "result": result_str,
                })

                all_messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result_str,
                })

        # Hit max iterations
        logger.warning("max_iterations_reached", iterations=iterations)
        return {
            "content": response.get("content", "Max iterations reached."),
            "tool_results": all_tool_results,
            "iterations": iterations,
            "usage": response.get("usage", {}),
        }


# Singleton
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client
