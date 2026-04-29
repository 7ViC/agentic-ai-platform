"""
Pydantic schemas for API request/response validation.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Tickets ────────────────────────────────────────────────

class TicketCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=500)
    description: str = Field(..., min_length=1)
    priority: str = Field(default="medium")
    category: Optional[str] = None
    requester_email: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TicketResponse(BaseModel):
    id: str
    title: str
    description: str
    status: str
    priority: str
    category: Optional[str]
    assigned_agent: Optional[str]
    requester_email: Optional[str]
    resolution: Optional[str]
    created_at: datetime
    updated_at: datetime



class TicketUpdate(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    status: Optional[str] = None
    priority: Optional[str] = None
    category: Optional[str] = None
    resolution: Optional[str] = None


# ── Agent Tasks ────────────────────────────────────────────

class TaskCreate(BaseModel):
    """Submit a natural-language task for the orchestrator."""
    instruction: str = Field(..., min_length=1, description="Natural language instruction")
    context: Dict[str, Any] = Field(default_factory=dict, description="Additional context")
    priority: str = Field(default="medium")
    callback_url: Optional[str] = None


class TaskResponse(BaseModel):
    id: str
    agent_type: str
    action: str
    status: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    error_message: Optional[str]
    iterations: int
    execution_time_ms: Optional[float]
    created_at: datetime



class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    progress: float = 0.0
    current_agent: Optional[str] = None
    steps_completed: int = 0
    total_steps: int = 0
    result: Optional[Dict[str, Any]] = None


# ── Approvals ──────────────────────────────────────────────

class ApprovalCreate(BaseModel):
    request_type: str
    title: str
    description: Optional[str] = None
    requester: str
    approver: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ApprovalDecision(BaseModel):
    status: str = Field(..., pattern="^(approved|rejected|escalated)$")
    decision_reason: Optional[str] = None
    approver: str


class ApprovalResponse(BaseModel):
    id: str
    request_type: str
    title: str
    description: Optional[str]
    requester: str
    approver: Optional[str]
    status: str
    decision_reason: Optional[str]
    auto_approved: bool
    created_at: datetime



# ── Knowledge ──────────────────────────────────────────────

class KnowledgeArticleCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=500)
    content: str = Field(..., min_length=1)
    category: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    source: Optional[str] = None


class KnowledgeArticleResponse(BaseModel):
    id: str
    title: str
    content: str
    category: Optional[str]
    tags: List[str]
    source: Optional[str]
    relevance_score: Optional[float]
    view_count: int
    is_active: bool
    created_at: datetime



class KnowledgeSearchQuery(BaseModel):
    query: str = Field(..., min_length=1)
    category: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)


# ── Workflows ──────────────────────────────────────────────

class WorkflowExecutionResponse(BaseModel):
    id: str
    workflow_name: str
    trigger_source: str
    status: str
    agents_involved: List[str]
    total_steps: int
    completed_steps: int
    execution_time_ms: Optional[float]
    created_at: datetime



# ── Agent Info ─────────────────────────────────────────────

class AgentInfo(BaseModel):
    name: str
    type: str
    description: str
    capabilities: List[str]
    status: str = "idle"
    tasks_completed: int = 0


class OrchestratorPlan(BaseModel):
    """The orchestrator's decomposition plan for a complex task."""
    task_id: str
    original_instruction: str
    steps: List[Dict[str, Any]]
    estimated_agents: List[str]
    estimated_duration_seconds: int


# ── WebSocket Messages ─────────────────────────────────────

class WSMessage(BaseModel):
    event: str
    task_id: Optional[str] = None
    agent: Optional[str] = None
    data: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now())


# ── Generic Responses ──────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    environment: str
    agents_available: int
    uptime_seconds: float


class PaginatedResponse(BaseModel):
    items: List[Any]
    total: int
    page: int
    page_size: int
    total_pages: int
