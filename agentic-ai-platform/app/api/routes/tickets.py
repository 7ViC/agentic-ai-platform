"""
Ticket management routes — CRUD + agent-powered resolution.
"""

from typing import Optional

from fastapi import APIRouter, HTTPException

from app.agents.orchestrator import get_orchestrator
from app.models.database import get_store
from app.models.schemas import TicketCreate, TicketUpdate
from app.services.ticket_service import TicketService

router = APIRouter(prefix="/tickets", tags=["Tickets"])


def _get_service() -> TicketService:
    return TicketService(get_store())


@router.post("", status_code=201)
async def create_ticket(data: TicketCreate):
    service = _get_service()
    return await service.create(data.model_dump())


@router.get("")
async def list_tickets(
    status: Optional[str] = None,
    priority: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    service = _get_service()
    return await service.list_all(status=status, priority=priority, limit=limit, offset=offset)


@router.get("/{ticket_id}")
async def get_ticket(ticket_id: str):
    service = _get_service()
    ticket = await service.get(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket


@router.patch("/{ticket_id}")
async def update_ticket(ticket_id: str, data: TicketUpdate):
    service = _get_service()
    ticket = await service.update(ticket_id, data.model_dump(exclude_unset=True))
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket


@router.delete("/{ticket_id}", status_code=204)
async def delete_ticket(ticket_id: str):
    service = _get_service()
    deleted = await service.delete(ticket_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Ticket not found")


@router.post("/{ticket_id}/resolve")
async def resolve_ticket_with_agent(ticket_id: str):
    """Use the AI agent to automatically resolve a ticket."""
    service = _get_service()
    ticket = await service.get(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")

    orchestrator = get_orchestrator()
    result = await orchestrator.process(
        instruction=f"Resolve this support ticket: Title: {ticket['title']}. Description: {ticket['description']}",
        context={"ticket_id": ticket_id, "priority": ticket.get("priority", "medium")},
    )
    return result
