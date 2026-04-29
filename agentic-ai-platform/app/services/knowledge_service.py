"""
Knowledge service — CRUD and search backed by BigQuery.
"""

import json
from typing import Any, Dict, List, Optional

import structlog

from app.models.database import BigQueryStore
from app.models.entities import TABLE_KNOWLEDGE, new_knowledge_article

logger = structlog.get_logger(__name__)


class KnowledgeService:
    def __init__(self, store: BigQueryStore):
        self.store = store

    async def create(self, data: dict) -> Dict[str, Any]:
        row = new_knowledge_article(
            title=data.get("title", ""),
            content=data.get("content", ""),
            category=data.get("category"),
            tags=json.dumps(data.get("tags", [])),
            source=data.get("source"),
        )
        return await self.store.insert(TABLE_KNOWLEDGE, row)

    async def get(self, article_id: str) -> Optional[Dict[str, Any]]:
        article = await self.store.get_by_id(TABLE_KNOWLEDGE, article_id)
        if article:
            # Increment view count
            new_count = (article.get("view_count") or 0) + 1
            await self.store.update(TABLE_KNOWLEDGE, article_id, {"view_count": new_count})
            article["view_count"] = new_count
        return article

    async def search(
        self,
        query: str,
        category: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        extra_filters = {}
        if category:
            extra_filters["category"] = category
        extra_filters["is_active"] = True

        return await self.store.search(
            TABLE_KNOWLEDGE,
            search_fields=["title", "content"],
            query_text=query,
            extra_filters=extra_filters,
            limit=top_k,
        )

    async def list_all(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        return await self.store.query(
            TABLE_KNOWLEDGE,
            filters={"is_active": True},
            order_by="created_at",
            descending=True,
            limit=limit,
            offset=offset,
        )

    async def delete(self, article_id: str) -> bool:
        existing = await self.get(article_id)
        if not existing:
            return False
        # Soft delete
        await self.store.update(TABLE_KNOWLEDGE, article_id, {"is_active": False})
        return True
