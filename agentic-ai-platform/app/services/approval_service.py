"""
Approval service — CRUD and routing logic backed by BigQuery.
"""

import json
from typing import Any, Dict, List, Optional

import structlog

from app.models.database import BigQueryStore
from app.models.entities import TABLE_APPROVALS, new_approval

logger = structlog.get_logger(__name__)


class ApprovalService:
    def __init__(self, store: BigQueryStore):
        self.store = store

    async def create(self, data: dict) -> Dict[str, Any]:
        row = new_approval(
            request_type=data.get("request_type", ""),
            title=data.get("title", ""),
            description=data.get("description"),
            requester=data.get("requester", ""),
            approver=data.get("approver"),
            metadata=json.dumps(data.get("metadata", {})),
        )
        return await self.store.insert(TABLE_APPROVALS, row)

    async def get(self, approval_id: str) -> Optional[Dict[str, Any]]:
        return await self.store.get_by_id(TABLE_APPROVALS, approval_id)

    async def list_pending(self, approver: Optional[str] = None) -> List[Dict[str, Any]]:
        filters: Dict[str, Any] = {"status": "pending"}
        if approver:
            filters["approver"] = approver

        return await self.store.query(
            TABLE_APPROVALS,
            filters=filters,
            order_by="created_at",
            descending=True,
        )

    async def decide(self, approval_id: str, decision: dict) -> Optional[Dict[str, Any]]:
        existing = await self.get(approval_id)
        if not existing:
            return None

        updates = {
            "status": decision["status"],
            "approver": decision.get("approver", ""),
        }
        if decision.get("decision_reason"):
            updates["decision_reason"] = decision["decision_reason"]

        return await self.store.update(TABLE_APPROVALS, approval_id, updates)
