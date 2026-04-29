"""
Approval management routes.
"""

from typing import Optional

from fastapi import APIRouter, HTTPException

from app.models.database import get_store
from app.models.schemas import ApprovalCreate, ApprovalDecision
from app.services.approval_service import ApprovalService

router = APIRouter(prefix="/approvals", tags=["Approvals"])


def _get_service() -> ApprovalService:
    return ApprovalService(get_store())


@router.post("", status_code=201)
async def create_approval(data: ApprovalCreate):
    service = _get_service()
    return await service.create(data.model_dump())


@router.get("/pending")
async def list_pending_approvals(approver: Optional[str] = None):
    service = _get_service()
    return await service.list_pending(approver=approver)


@router.get("/{approval_id}")
async def get_approval(approval_id: str):
    service = _get_service()
    approval = await service.get(approval_id)
    if not approval:
        raise HTTPException(status_code=404, detail="Approval not found")
    return approval


@router.post("/{approval_id}/decide")
async def decide_approval(approval_id: str, decision: ApprovalDecision):
    service = _get_service()
    result = await service.decide(approval_id, decision.model_dump())
    if not result:
        raise HTTPException(status_code=404, detail="Approval not found")
    return result
