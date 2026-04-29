from app.api.routes.tasks import router as tasks_router
from app.api.routes.tickets import router as tickets_router
from app.api.routes.approvals import router as approvals_router
from app.api.routes.knowledge import router as knowledge_router

__all__ = ["tasks_router", "tickets_router", "approvals_router", "knowledge_router"]
