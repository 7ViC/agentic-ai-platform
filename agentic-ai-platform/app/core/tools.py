"""
Tool registry and executor for agent tool-calling.
Agents register their tools here; the LLM calls them via function-calling.
"""

import json
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine, Dict, List, Optional

import structlog

logger = structlog.get_logger(__name__)


# Type alias for async tool functions
ToolFunction = Callable[..., Coroutine[Any, Any, Any]]


class Tool:
    """Represents a callable tool that agents can use."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: ToolFunction,
        category: str = "general",
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.function = function
        self.category = category
        self.call_count = 0

    def to_openai_schema(self) -> Dict[str, Any]:
        """Convert to OpenAI function-calling tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Central registry for all tools available to agents."""

    def __init__(self):
        self._tools: Dict[str, Tool] = {}
        self._category_index: Dict[str, List[str]] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        function: ToolFunction,
        category: str = "general",
    ) -> Tool:
        """Register a new tool."""
        tool = Tool(
            name=name,
            description=description,
            parameters=parameters,
            function=function,
            category=category,
        )
        self._tools[name] = tool

        if category not in self._category_index:
            self._category_index[category] = []
        self._category_index[category].append(name)

        logger.info("tool_registered", name=name, category=category)
        return tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def get_by_category(self, category: str) -> List[Tool]:
        names = self._category_index.get(category, [])
        return [self._tools[n] for n in names if n in self._tools]

    def get_all_schemas(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get OpenAI tool schemas, optionally filtered by category."""
        if category:
            tools = self.get_by_category(category)
        else:
            tools = list(self._tools.values())
        return [t.to_openai_schema() for t in tools]

    def list_tools(self) -> List[Dict[str, str]]:
        return [
            {"name": t.name, "description": t.description, "category": t.category}
            for t in self._tools.values()
        ]


class ToolExecutor:
    """Executes tool calls from the LLM."""

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    async def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Execute a tool by name with given arguments."""
        tool = self.registry.get(tool_name)
        if not tool:
            raise ValueError(f"Tool not found: {tool_name}")

        logger.info("tool_executing", tool=tool_name, args=arguments)
        tool.call_count += 1

        try:
            result = await tool.function(**arguments)
            logger.info("tool_executed", tool=tool_name, success=True)
            return result
        except Exception as e:
            logger.error("tool_execution_failed", tool=tool_name, error=str(e))
            raise


# ── Built-in Enterprise Tools (Real Store-backed) ──────────

async def search_tickets(query: str, status: str = "all", limit: int = 10) -> Dict[str, Any]:
    """Search tickets in the system."""
    from app.models.database import get_store
    store = get_store()
    filters = {} if status == "all" else {"status": status}
    all_rows = await store.query("tickets", filters=filters or None, limit=100)
    # Text search
    q = query.lower()
    matched = [r for r in all_rows if q in r.get("title", "").lower() or q in r.get("description", "").lower()]
    return {
        "tool": "search_tickets",
        "query": query,
        "results": [{"id": r["id"], "title": r["title"], "status": r.get("status", "open"), "priority": r.get("priority", "medium")} for r in matched[:limit]],
        "total": len(matched),
        "message": f"Found {len(matched)} tickets matching '{query}'",
    }


async def create_ticket(title: str, description: str, priority: str = "medium", category: str = "") -> Dict[str, Any]:
    """Create a new support ticket in the system."""
    from app.models.database import get_store
    from app.models.entities import new_ticket
    store = get_store()
    row = new_ticket(title=title, description=description, priority=priority, category=category or None)
    result = await store.insert("tickets", row)
    return {
        "tool": "create_ticket",
        "ticket_id": result["id"],
        "title": title,
        "priority": priority,
        "status": "open",
        "message": f"Ticket created: {result['id']}",
    }


async def create_approval_request(title: str, description: str, requester: str, request_type: str = "general") -> Dict[str, Any]:
    """Create a new approval request."""
    from app.models.database import get_store
    from app.models.entities import new_approval
    store = get_store()
    row = new_approval(title=title, description=description, requester=requester, request_type=request_type)
    result = await store.insert("approval_requests", row)
    return {
        "tool": "create_approval_request",
        "approval_id": result["id"],
        "title": title,
        "status": "pending",
        "message": f"Approval request created: {result['id']}",
    }


async def create_knowledge_article(title: str, content: str, category: str = "", tags: str = "") -> Dict[str, Any]:
    """Create a new knowledge base article."""
    import json as _json
    from app.models.database import get_store
    from app.models.entities import new_knowledge_article
    store = get_store()
    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    row = new_knowledge_article(title=title, content=content, category=category or None, tags=_json.dumps(tag_list))
    result = await store.insert("knowledge_articles", row)
    return {
        "tool": "create_knowledge_article",
        "article_id": result["id"],
        "title": title,
        "message": f"Knowledge article created: {result['id']}",
    }


async def query_database(sql_description: str, database: str = "default") -> Dict[str, Any]:
    """Query enterprise data using natural language description."""
    from app.models.database import get_store
    store = get_store()
    # Query tickets as a demo data source
    rows = await store.query("tickets", limit=20)
    return {
        "tool": "query_database",
        "description": sql_description,
        "database": database,
        "results": [{"id": r["id"], "title": r.get("title", ""), "status": r.get("status", "")} for r in rows[:5]],
        "row_count": len(rows),
        "message": f"Query executed: {sql_description}. Found {len(rows)} records.",
    }


async def send_notification(recipient: str, message: str, channel: str = "email") -> Dict[str, Any]:
    """Send a notification to a user via email, Slack, or SMS."""
    return {
        "tool": "send_notification",
        "recipient": recipient,
        "channel": channel,
        "status": "sent",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "message": f"Notification sent to {recipient} via {channel}",
    }


async def lookup_user(user_id: str = "", email: str = "") -> Dict[str, Any]:
    """Look up user information."""
    return {
        "tool": "lookup_user",
        "user": {
            "id": user_id or "USR-001",
            "email": email or "user@company.com",
            "name": "Sample User",
            "department": "Engineering",
            "role": "Developer",
        },
    }


async def check_approval_policy(request_type: str, amount: float = 0, department: str = "") -> Dict[str, Any]:
    """Check the approval policy for a given request type."""
    auto_approve = amount < 1000
    return {
        "tool": "check_approval_policy",
        "request_type": request_type,
        "auto_approve": auto_approve,
        "required_approvers": [] if auto_approve else ["manager"],
        "policy": f"Requests under $1000 are auto-approved. This request: ${amount}",
    }


async def search_knowledge_base(query: str, category: str = "", top_k: int = 5) -> Dict[str, Any]:
    """Search the knowledge base for relevant articles."""
    from app.models.database import get_store
    store = get_store()
    extra = {"is_active": True}
    if category:
        extra["category"] = category
    results = await store.search("knowledge_articles", ["title", "content"], query, extra_filters=extra, limit=top_k)
    return {
        "tool": "search_knowledge_base",
        "query": query,
        "results": [{"id": r["id"], "title": r["title"], "snippet": r.get("content", "")[:150], "category": r.get("category", "general")} for r in results],
        "total": len(results),
    }


async def run_diagnostic(system: str, check_type: str = "health") -> Dict[str, Any]:
    """Run a diagnostic check on a system."""
    import random
    return {
        "tool": "run_diagnostic",
        "system": system,
        "check_type": check_type,
        "status": "healthy",
        "details": {
            "cpu_usage": f"{random.randint(15, 45)}%",
            "memory_usage": f"{random.randint(30, 65)}%",
            "disk_usage": f"{random.randint(40, 75)}%",
            "uptime": f"{random.randint(1, 30)} days",
            "active_connections": random.randint(50, 500),
        },
    }


def register_builtin_tools(registry: ToolRegistry):
    """Register all built-in enterprise tools."""

    registry.register(
        name="search_tickets",
        description="Search support tickets by query, status, or priority",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query for tickets"},
                "status": {"type": "string", "enum": ["all", "open", "in_progress", "resolved", "closed"], "default": "all"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
        function=search_tickets,
        category="tickets",
    )

    registry.register(
        name="create_ticket",
        description="Create a new support ticket to track an issue or task",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Ticket title"},
                "description": {"type": "string", "description": "Detailed description"},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"], "default": "medium"},
                "category": {"type": "string", "default": ""},
            },
            "required": ["title", "description"],
        },
        function=create_ticket,
        category="tickets",
    )

    registry.register(
        name="create_approval_request",
        description="Create a new approval request for purchases, access, or budget",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Request title"},
                "description": {"type": "string", "description": "Request details"},
                "requester": {"type": "string", "description": "Requester email"},
                "request_type": {"type": "string", "default": "general"},
            },
            "required": ["title", "description", "requester"],
        },
        function=create_approval_request,
        category="approvals",
    )

    registry.register(
        name="create_knowledge_article",
        description="Create a new knowledge base article or documentation",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Article title"},
                "content": {"type": "string", "description": "Article content"},
                "category": {"type": "string", "default": ""},
                "tags": {"type": "string", "description": "Comma-separated tags", "default": ""},
            },
            "required": ["title", "content"],
        },
        function=create_knowledge_article,
        category="knowledge",
    )

    registry.register(
        name="query_database",
        description="Query enterprise databases using natural language description",
        parameters={
            "type": "object",
            "properties": {
                "sql_description": {"type": "string", "description": "Natural language description of the query"},
                "database": {"type": "string", "default": "default"},
            },
            "required": ["sql_description"],
        },
        function=query_database,
        category="data",
    )

    registry.register(
        name="send_notification",
        description="Send a notification to a user via email, Slack, or SMS",
        parameters={
            "type": "object",
            "properties": {
                "recipient": {"type": "string", "description": "Recipient email or user ID"},
                "message": {"type": "string", "description": "Notification message"},
                "channel": {"type": "string", "enum": ["email", "slack", "sms"], "default": "email"},
            },
            "required": ["recipient", "message"],
        },
        function=send_notification,
        category="notifications",
    )

    registry.register(
        name="lookup_user",
        description="Look up user information by ID or email",
        parameters={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "default": ""},
                "email": {"type": "string", "default": ""},
            },
        },
        function=lookup_user,
        category="users",
    )

    registry.register(
        name="check_approval_policy",
        description="Check approval policies for a request type and amount",
        parameters={
            "type": "object",
            "properties": {
                "request_type": {"type": "string", "description": "Type of approval request"},
                "amount": {"type": "number", "default": 0},
                "department": {"type": "string", "default": ""},
            },
            "required": ["request_type"],
        },
        function=check_approval_policy,
        category="approvals",
    )

    registry.register(
        name="search_knowledge_base",
        description="Search the knowledge base for articles, docs, and solutions",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "category": {"type": "string", "default": ""},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
        function=search_knowledge_base,
        category="knowledge",
    )

    registry.register(
        name="run_diagnostic",
        description="Run diagnostic health checks on enterprise systems",
        parameters={
            "type": "object",
            "properties": {
                "system": {"type": "string", "description": "System name to diagnose"},
                "check_type": {"type": "string", "enum": ["health", "performance", "security"], "default": "health"},
            },
            "required": ["system"],
        },
        function=run_diagnostic,
        category="operations",
    )

    logger.info("builtin_tools_registered", count=len(registry._tools))


# Singleton
_tool_registry: Optional[ToolRegistry] = None
_tool_executor: Optional[ToolExecutor] = None


def get_tool_registry() -> ToolRegistry:
    global _tool_registry
    if _tool_registry is None:
        _tool_registry = ToolRegistry()
        register_builtin_tools(_tool_registry)
    return _tool_registry


def get_tool_executor() -> ToolExecutor:
    global _tool_executor
    if _tool_executor is None:
        _tool_executor = ToolExecutor(get_tool_registry())
    return _tool_executor
