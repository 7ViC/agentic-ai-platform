"""
Ticket service — CRUD operations backed by BigQuery.
"""

import json
from typing import Any, Dict, List, Optional

import structlog

from app.models.database import BigQueryStore
from app.models.entities import TABLE_TICKETS, new_ticket

logger = structlog.get_logger(__name__)


class TicketService:
    def __init__(self, store: BigQueryStore):
        self.store = store

    async def create(self, data: dict) -> Dict[str, Any]:
        row = new_ticket(
            title=data.get("title", ""),
            description=data.get("description", ""),
            priority=data.get("priority", "medium"),
            category=data.get("category"),
            requester_email=data.get("requester_email"),
            metadata=json.dumps(data.get("metadata", {})),
        )
        result = await self.store.insert(TABLE_TICKETS, row)
        logger.info("ticket_created", ticket_id=result["id"])
        return result

    async def get(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        return await self.store.get_by_id(TABLE_TICKETS, ticket_id)

    async def list_all(
        self,
        status: Optional[str] = None,
        priority: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        filters = {}
        if status:
            filters["status"] = status
        if priority:
            filters["priority"] = priority

        return await self.store.query(
            TABLE_TICKETS,
            filters=filters or None,
            order_by="created_at",
            descending=True,
            limit=limit,
            offset=offset,
        )

    async def update(self, ticket_id: str, updates: dict) -> Optional[Dict[str, Any]]:
        existing = await self.get(ticket_id)
        if not existing:
            return None

        clean_updates = {k: v for k, v in updates.items() if v is not None}
        return await self.store.update(TABLE_TICKETS, ticket_id, clean_updates)

    async def delete(self, ticket_id: str) -> bool:
        return await self.store.delete(TABLE_TICKETS, ticket_id)

    async def count(self, status: Optional[str] = None) -> int:
        filters = {"status": status} if status else None
        return await self.store.count(TABLE_TICKETS, filters)
