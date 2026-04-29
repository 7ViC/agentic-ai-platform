"""
Entity constants and table names for the BigQuery data model.
Since BigQuery uses dict-based rows, entities are defined as
table names + default field values rather than ORM models.
"""

# ── Table Names ────────────────────────────────────────────

TABLE_TICKETS = "tickets"
TABLE_AGENT_TASKS = "agent_tasks"
TABLE_APPROVALS = "approval_requests"
TABLE_KNOWLEDGE = "knowledge_articles"
TABLE_WORKFLOWS = "workflow_executions"

# ── Status / Priority Enums ────────────────────────────────

TICKET_STATUSES = {"open", "in_progress", "waiting", "resolved", "closed"}
TICKET_PRIORITIES = {"low", "medium", "high", "critical"}

TASK_STATUSES = {"pending", "running", "completed", "failed", "cancelled"}

APPROVAL_STATUSES = {"pending", "approved", "rejected", "escalated"}


# ── Default Row Factories ──────────────────────────────────

def new_ticket(**kwargs) -> dict:
    row = {
        "title": "",
        "description": "",
        "status": "open",
        "priority": "medium",
        "category": None,
        "assigned_agent": None,
        "requester_email": None,
        "resolution": None,
        "metadata": "{}",
    }
    row.update(kwargs)
    return row


def new_approval(**kwargs) -> dict:
    row = {
        "task_id": None,
        "request_type": "",
        "title": "",
        "description": None,
        "requester": "",
        "approver": None,
        "status": "pending",
        "decision_reason": None,
        "auto_approved": False,
        "metadata": "{}",
    }
    row.update(kwargs)
    return row


def new_knowledge_article(**kwargs) -> dict:
    row = {
        "title": "",
        "content": "",
        "category": None,
        "tags": "[]",
        "source": None,
        "relevance_score": None,
        "view_count": 0,
        "is_active": True,
    }
    row.update(kwargs)
    return row


def new_agent_task(**kwargs) -> dict:
    row = {
        "ticket_id": None,
        "agent_type": "",
        "action": "",
        "input_data": "{}",
        "output_data": "{}",
        "status": "pending",
        "error_message": None,
        "iterations": 0,
        "execution_time_ms": None,
    }
    row.update(kwargs)
    return row
