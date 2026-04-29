"""
Knowledge base management routes — CRUD + AI-powered search.
"""

from fastapi import APIRouter, HTTPException

from app.agents.orchestrator import get_orchestrator
from app.models.database import get_store
from app.models.schemas import KnowledgeArticleCreate, KnowledgeSearchQuery
from app.services.knowledge_service import KnowledgeService

router = APIRouter(prefix="/knowledge", tags=["Knowledge Base"])


def _get_service() -> KnowledgeService:
    return KnowledgeService(get_store())


@router.post("", status_code=201)
async def create_article(data: KnowledgeArticleCreate):
    service = _get_service()
    return await service.create(data.model_dump())


@router.get("")
async def list_articles(limit: int = 50, offset: int = 0):
    service = _get_service()
    return await service.list_all(limit=limit, offset=offset)


@router.get("/{article_id}")
async def get_article(article_id: str):
    service = _get_service()
    article = await service.get(article_id)
    if not article:
        raise HTTPException(status_code=404, detail="Article not found")
    return article


@router.post("/search")
async def search_knowledge(query: KnowledgeSearchQuery):
    service = _get_service()
    return await service.search(query=query.query, category=query.category, top_k=query.top_k)


@router.post("/ai-search")
async def ai_powered_search(query: KnowledgeSearchQuery):
    orchestrator = get_orchestrator()
    result = await orchestrator.process(
        instruction=f"Search the knowledge base for: {query.query}",
        context={"category": query.category, "top_k": query.top_k},
    )
    return result


@router.delete("/{article_id}", status_code=204)
async def delete_article(article_id: str):
    service = _get_service()
    deleted = await service.delete(article_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Article not found")
