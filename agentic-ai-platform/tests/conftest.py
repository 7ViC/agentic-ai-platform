"""
Shared test fixtures — uses BigQueryStore in-memory mode.
"""

import asyncio

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from starlette.testclient import TestClient

from app.main import app
from app.models.database import get_store


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(autouse=True)
async def setup_store():
    """Initialize and clear the in-memory store before each test."""
    store = get_store()
    await store.init()
    yield
    store.clear_all()


@pytest_asyncio.fixture
async def client() -> AsyncClient:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def sync_client():
    """Starlette TestClient for sync tests and full route coverage."""
    with TestClient(app) as tc:
        yield tc
