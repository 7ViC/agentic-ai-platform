"""
Task orchestration routes — Submit tasks, check status, list agents.
"""

from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.agents.orchestrator import get_orchestrator
from app.core.memory import get_memory_store
from app.models.schemas import AgentInfo, TaskCreate, TaskStatusResponse

router = APIRouter(prefix="/tasks", tags=["Tasks & Orchestration"])

# In-memory task tracker (production: use DB or Redis)
_task_store: dict = {}


@router.post("", status_code=202)
async def submit_task(task: TaskCreate, background_tasks: BackgroundTasks):
    """
    Submit a natural-language task for the orchestrator.
    The task is decomposed and routed to appropriate agents.
    Returns immediately with a task_id for status polling.
    """
    import uuid

    task_id = str(uuid.uuid4())
    _task_store[task_id] = {"status": "accepted", "result": None}

    async def run_task():
        _task_store[task_id]["status"] = "running"
        try:
            orchestrator = get_orchestrator()
            result = await orchestrator.process(
                instruction=task.instruction,
                context=task.context,
                task_id=task_id,
            )
            _task_store[task_id] = {"status": "completed", "result": result}
        except Exception as e:
            _task_store[task_id] = {"status": "failed", "result": None, "error": str(e)}

    background_tasks.add_task(run_task)

    return {
        "task_id": task_id,
        "status": "accepted",
        "message": "Task submitted to orchestrator. Poll /tasks/{task_id}/status for updates.",
    }


@router.post("/sync")
async def submit_task_sync(task: TaskCreate):
    """
    Submit a task and wait for the result (synchronous).
    Use for simpler tasks that complete quickly.
    """
    orchestrator = get_orchestrator()
    result = await orchestrator.process(
        instruction=task.instruction,
        context=task.context,
    )
    return result


@router.get("/{task_id}/status")
async def get_task_status(task_id: str):
    """Poll task execution status."""
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")
    return _task_store[task_id]


@router.get("/{task_id}/result")
async def get_task_result(task_id: str):
    """Get the final result of a completed task."""
    if task_id not in _task_store:
        raise HTTPException(status_code=404, detail="Task not found")

    task_data = _task_store[task_id]
    if task_data["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Task is not yet completed. Current status: {task_data['status']}",
        )

    return task_data["result"]


@router.get("/agents", response_model=list[AgentInfo])
async def list_agents():
    """List all available agents and their capabilities."""
    orchestrator = get_orchestrator()
    agents = orchestrator.get_agent_info()
    return [
        AgentInfo(
            name=a["name"],
            type=a["name"],
            description=a["description"],
            capabilities=a["capabilities"],
            tasks_completed=a["tasks_completed"],
        )
        for a in agents
    ]


@router.get("/memory/stats")
async def get_memory_stats():
    """Get memory store statistics."""
    memory = get_memory_store()
    return memory.stats()


@router.get("/memory/{task_id}")
async def get_task_memory(task_id: str):
    """Inspect memory stored during task execution."""
    memory = get_memory_store()
    context = await memory.get_task_context(task_id)
    return {"task_id": task_id, "memory_entries": context}
