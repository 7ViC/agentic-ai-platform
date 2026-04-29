"""
BigQuery client wrapper.
Provides a unified interface for data operations.
Falls back to an in-memory store when BigQuery is not configured (local dev / tests).
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import structlog

from app.config import get_settings

logger = structlog.get_logger(__name__)
settings = get_settings()


def generate_id() -> str:
    return str(uuid.uuid4())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BigQueryStore:
    """
    Data store abstraction over BigQuery.
    When GCP_PROJECT_ID is not set, uses an in-memory dict store
    so local dev and tests work without any GCP credentials.
    """

    def __init__(self):
        self._client = None
        self._use_bigquery = False
        self._memory_tables: Dict[str, List[Dict[str, Any]]] = {}

    async def init(self):
        """Initialize the store — connect to BigQuery or set up in-memory tables."""
        if settings.gcp_project_id and settings.gcp_project_id != "your-gcp-project-id":  # pragma: no cover
            try:
                from google.cloud import bigquery

                self._client = bigquery.Client(project=settings.gcp_project_id)
                self._use_bigquery = True
                await self._ensure_dataset()
                await self._ensure_tables()
                logger.info("bigquery_initialized", project=settings.gcp_project_id, dataset=settings.bq_dataset)
            except Exception as e:
                logger.warning("bigquery_init_failed_using_memory", error=str(e))
                self._use_bigquery = False
        else:
            logger.info("using_in_memory_store", reason="GCP_PROJECT_ID not configured")

        # Initialize in-memory tables
        for table in ["tickets", "agent_tasks", "approval_requests", "knowledge_articles", "workflow_executions"]:
            if table not in self._memory_tables:
                self._memory_tables[table] = []

    async def close(self):
        if self._client:
            self._client.close()
            logger.info("bigquery_client_closed")

    # ── Core Operations ────────────────────────────────────

    async def insert(self, table: str, row: Dict[str, Any]) -> Dict[str, Any]:
        """Insert a row into a table. Returns the inserted row."""
        if "id" not in row:
            row["id"] = generate_id()
        if "created_at" not in row:
            row["created_at"] = utc_now()
        if "updated_at" not in row:
            row["updated_at"] = utc_now()

        if self._use_bigquery:  # pragma: no cover
            full_table = f"{settings.bq_full_dataset}.{table}"
            errors = self._client.insert_rows_json(full_table, [row])
            if errors:
                raise RuntimeError(f"BigQuery insert errors: {errors}")
            logger.debug("bq_insert", table=table, id=row["id"])
        else:
            self._memory_tables.setdefault(table, []).append(row)

        return row

    async def query(
        self,
        table: str,
        filters: Optional[Dict[str, Any]] = None,
        order_by: Optional[str] = None,
        descending: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Query rows from a table with optional filters."""
        if self._use_bigquery:  # pragma: no cover
            return await self._bq_query(table, filters, order_by, descending, limit, offset)
        else:
            return self._memory_query(table, filters, order_by, descending, limit, offset)

    async def get_by_id(self, table: str, row_id: str) -> Optional[Dict[str, Any]]:
        """Get a single row by ID."""
        results = await self.query(table, filters={"id": row_id}, limit=1)
        return results[0] if results else None

    async def update(self, table: str, row_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Update a row by ID. Returns the updated row."""
        updates["updated_at"] = utc_now()

        if self._use_bigquery:  # pragma: no cover
            set_clauses = ", ".join(f"{k} = @{k}" for k in updates)
            query_str = f"UPDATE `{settings.bq_full_dataset}.{table}` SET {set_clauses} WHERE id = @row_id"
            job_config = self._make_query_config({"row_id": row_id, **updates})
            self._client.query(query_str, job_config=job_config).result()
        else:
            rows = self._memory_tables.get(table, [])
            for row in rows:
                if row["id"] == row_id:
                    row.update(updates)
                    return row
            return None

        return await self.get_by_id(table, row_id)  # pragma: no cover

    async def delete(self, table: str, row_id: str) -> bool:
        """Delete a row by ID."""
        if self._use_bigquery:  # pragma: no cover
            query_str = f"DELETE FROM `{settings.bq_full_dataset}.{table}` WHERE id = @row_id"
            job_config = self._make_query_config({"row_id": row_id})
            result = self._client.query(query_str, job_config=job_config).result()
            return result.num_dml_affected_rows > 0
        else:
            rows = self._memory_tables.get(table, [])
            for i, row in enumerate(rows):
                if row["id"] == row_id:
                    rows.pop(i)
                    return True
            return False

    async def search(
        self,
        table: str,
        search_fields: List[str],
        query_text: str,
        extra_filters: Optional[Dict[str, Any]] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Text search across specified fields."""
        if self._use_bigquery:  # pragma: no cover
            conditions = " OR ".join(f"LOWER({f}) LIKE LOWER(@search_term)" for f in search_fields)
            where = f"({conditions})"
            if extra_filters:
                for k, v in extra_filters.items():
                    where += f" AND {k} = @{k}"

            query_str = f"SELECT * FROM `{settings.bq_full_dataset}.{table}` WHERE {where} LIMIT {limit}"
            params = {"search_term": f"%{query_text}%", **(extra_filters or {})}
            job_config = self._make_query_config(params)
            result = self._client.query(query_str, job_config=job_config).result()
            return [dict(row) for row in result]
        else:
            return self._memory_search(table, search_fields, query_text, extra_filters, limit)

    async def count(self, table: str, filters: Optional[Dict[str, Any]] = None) -> int:
        """Count rows matching filters."""
        if self._use_bigquery:  # pragma: no cover
            where = self._build_where(filters)
            query_str = f"SELECT COUNT(*) as cnt FROM `{settings.bq_full_dataset}.{table}`{where}"
            params = filters or {}
            job_config = self._make_query_config(params)
            result = self._client.query(query_str, job_config=job_config).result()
            return list(result)[0]["cnt"]
        else:
            rows = self._memory_query(table, filters, limit=999999)
            return len(rows)

    # ── BigQuery Helpers (require live BQ) ──────────────────

    async def _ensure_dataset(self):  # pragma: no cover
        from google.cloud import bigquery
        dataset_ref = bigquery.DatasetReference(settings.gcp_project_id, settings.bq_dataset)
        try:
            self._client.get_dataset(dataset_ref)
        except Exception:
            dataset = bigquery.Dataset(dataset_ref)
            dataset.location = settings.bq_location
            self._client.create_dataset(dataset)
            logger.info("bq_dataset_created", dataset=settings.bq_dataset)

    async def _ensure_tables(self):
        from google.cloud import bigquery

        tables = {
            "tickets": [
                bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("title", "STRING"),
                bigquery.SchemaField("description", "STRING"),
                bigquery.SchemaField("status", "STRING"),
                bigquery.SchemaField("priority", "STRING"),
                bigquery.SchemaField("category", "STRING"),
                bigquery.SchemaField("assigned_agent", "STRING"),
                bigquery.SchemaField("requester_email", "STRING"),
                bigquery.SchemaField("resolution", "STRING"),
                bigquery.SchemaField("metadata", "JSON"),
                bigquery.SchemaField("created_at", "TIMESTAMP"),
                bigquery.SchemaField("updated_at", "TIMESTAMP"),
            ],
            "approval_requests": [
                bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("task_id", "STRING"),
                bigquery.SchemaField("request_type", "STRING"),
                bigquery.SchemaField("title", "STRING"),
                bigquery.SchemaField("description", "STRING"),
                bigquery.SchemaField("requester", "STRING"),
                bigquery.SchemaField("approver", "STRING"),
                bigquery.SchemaField("status", "STRING"),
                bigquery.SchemaField("decision_reason", "STRING"),
                bigquery.SchemaField("auto_approved", "BOOLEAN"),
                bigquery.SchemaField("metadata", "JSON"),
                bigquery.SchemaField("created_at", "TIMESTAMP"),
                bigquery.SchemaField("updated_at", "TIMESTAMP"),
            ],
            "knowledge_articles": [
                bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("title", "STRING"),
                bigquery.SchemaField("content", "STRING"),
                bigquery.SchemaField("category", "STRING"),
                bigquery.SchemaField("tags", "JSON"),
                bigquery.SchemaField("source", "STRING"),
                bigquery.SchemaField("relevance_score", "FLOAT64"),
                bigquery.SchemaField("view_count", "INTEGER"),
                bigquery.SchemaField("is_active", "BOOLEAN"),
                bigquery.SchemaField("created_at", "TIMESTAMP"),
                bigquery.SchemaField("updated_at", "TIMESTAMP"),
            ],
            "agent_tasks": [
                bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("ticket_id", "STRING"),
                bigquery.SchemaField("agent_type", "STRING"),
                bigquery.SchemaField("action", "STRING"),
                bigquery.SchemaField("input_data", "JSON"),
                bigquery.SchemaField("output_data", "JSON"),
                bigquery.SchemaField("status", "STRING"),
                bigquery.SchemaField("error_message", "STRING"),
                bigquery.SchemaField("iterations", "INTEGER"),
                bigquery.SchemaField("execution_time_ms", "FLOAT64"),
                bigquery.SchemaField("created_at", "TIMESTAMP"),
                bigquery.SchemaField("updated_at", "TIMESTAMP"),
            ],
            "workflow_executions": [
                bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("workflow_name", "STRING"),
                bigquery.SchemaField("trigger_source", "STRING"),
                bigquery.SchemaField("input_data", "JSON"),
                bigquery.SchemaField("output_data", "JSON"),
                bigquery.SchemaField("status", "STRING"),
                bigquery.SchemaField("agents_involved", "JSON"),
                bigquery.SchemaField("total_steps", "INTEGER"),
                bigquery.SchemaField("completed_steps", "INTEGER"),
                bigquery.SchemaField("execution_time_ms", "FLOAT64"),
                bigquery.SchemaField("created_at", "TIMESTAMP"),
                bigquery.SchemaField("updated_at", "TIMESTAMP"),
            ],
        }

        for table_name, schema in tables.items():
            table_id = f"{settings.bq_full_dataset}.{table_name}"
            try:
                self._client.get_table(table_id)
            except Exception:
                table = bigquery.Table(table_id, schema=schema)
                self._client.create_table(table)
                logger.info("bq_table_created", table=table_name)

    async def _bq_query(self, table, filters, order_by, descending, limit, offset):
        where = self._build_where(filters)
        order = f" ORDER BY {order_by} {'DESC' if descending else 'ASC'}" if order_by else " ORDER BY created_at DESC"
        query_str = f"SELECT * FROM `{settings.bq_full_dataset}.{table}`{where}{order} LIMIT {limit} OFFSET {offset}"
        job_config = self._make_query_config(filters or {})
        result = self._client.query(query_str, job_config=job_config).result()
        return [dict(row) for row in result]

    def _build_where(self, filters):
        if not filters:
            return ""
        conditions = " AND ".join(f"{k} = @{k}" for k in filters)
        return f" WHERE {conditions}"

    def _make_query_config(self, params):
        from google.cloud import bigquery

        query_params = []
        for k, v in params.items():
            if isinstance(v, bool):
                query_params.append(bigquery.ScalarQueryParameter(k, "BOOL", v))
            elif isinstance(v, int):
                query_params.append(bigquery.ScalarQueryParameter(k, "INT64", v))
            elif isinstance(v, float):
                query_params.append(bigquery.ScalarQueryParameter(k, "FLOAT64", v))
            else:
                query_params.append(bigquery.ScalarQueryParameter(k, "STRING", str(v)))

        return bigquery.QueryJobConfig(query_parameters=query_params)

    # ── In-Memory Helpers ──────────────────────────────────

    def _memory_query(self, table, filters, order_by=None, descending=True, limit=50, offset=0):
        rows = list(self._memory_tables.get(table, []))

        if filters:
            for k, v in filters.items():
                rows = [r for r in rows if r.get(k) == v]

        if order_by:
            rows.sort(key=lambda r: r.get(order_by, ""), reverse=descending)
        else:
            rows.sort(key=lambda r: r.get("created_at", ""), reverse=True)

        return rows[offset: offset + limit]

    def _memory_search(self, table, search_fields, query_text, extra_filters, limit):
        rows = list(self._memory_tables.get(table, []))
        query_lower = query_text.lower()

        results = []
        for row in rows:
            # Apply extra filters first
            if extra_filters:
                skip = False
                for k, v in extra_filters.items():
                    if row.get(k) != v:
                        skip = True
                        break
                if skip:
                    continue

            # Text search
            for field in search_fields:
                val = row.get(field, "")
                if isinstance(val, str) and query_lower in val.lower():
                    results.append(row)
                    break

            if len(results) >= limit:
                break

        return results

    def clear_all(self):
        """Clear all in-memory tables (for testing)."""
        for table in self._memory_tables:
            self._memory_tables[table] = []


# Singleton
_store: Optional[BigQueryStore] = None


def get_store() -> BigQueryStore:
    global _store
    if _store is None:
        _store = BigQueryStore()
    return _store
