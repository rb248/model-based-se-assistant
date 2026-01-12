import os
import sqlite3
import pytest
from fastapi.testclient import TestClient
from pathlib import Path

# Override the database path for testing
TEST_DB_PATH = Path("test_projects_api.db")
if TEST_DB_PATH.exists():
    TEST_DB_PATH.unlink()

# We need to set the PROJECTS_DIR before importing storage if possible,
# or patch the storage instance.
# Since we can't easily change the global variable in `backend.config`,
# we will patch the storage instance in the router.

from backend.storage import ProjectStorage
from backend.routers import projects as projects_router
from backend.api import app

@pytest.fixture
def client():
    # Setup test storage
    test_storage = ProjectStorage(db_path=TEST_DB_PATH)

    # Patch the router's storage
    original_storage = projects_router.storage
    projects_router.storage = test_storage

    # Create TestClient
    client = TestClient(app)

    yield client, test_storage

    # Teardown
    projects_router.storage = original_storage
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()

def test_list_projects(client):
    api_client, storage = client

    # 1. Test empty list
    response = api_client.get("/projects")
    assert response.status_code == 200
    assert response.json() == []

    # 2. Add a project with no versions
    storage.ensure_project("p1", name="Project 1", description="Desc 1", tags=["t1"])

    response = api_client.get("/projects")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["project_id"] == "p1"
    assert data[0]["latest_version_id"] is None

    # 3. Add a project with versions
    storage.ensure_project("p2", name="Project 2")
    storage.create_version(
        project_id="p2",
        parent_version_id=None,
        status="draft",
        summary="v1",
        metrics={}, model_ir={}, analysis={}, code={}, tests={}, critique={}, plantuml_path=None,
        version_id="v1"
    )
    # Add a newer version
    import time
    time.sleep(1.1) # Ensure timestamp difference (SQLite stores string, but we want to be sure)
    storage.create_version(
        project_id="p2",
        parent_version_id="v1",
        status="completed",
        summary="v2",
        metrics={}, model_ir={}, analysis={}, code={}, tests={}, critique={}, plantuml_path=None,
        quality_score=0.95,
        version_id="v2"
    )

    response = api_client.get("/projects")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2

    # Find p2
    p2 = next(p for p in data if p["project_id"] == "p2")
    assert p2["latest_version_id"] == "v2"
    assert p2["latest_status"] == "completed"
    assert p2["latest_quality_score"] == 0.95

def test_list_projects_order(client):
    api_client, storage = client

    # Create p1 (older)
    storage.ensure_project("p1", name="Old Project")

    import time
    time.sleep(1.1)

    # Create p2 (newer)
    storage.ensure_project("p2", name="New Project")

    response = api_client.get("/projects")
    data = response.json()

    # Should be ordered by updated_at DESC (p2 first)
    assert data[0]["project_id"] == "p2"
    assert data[1]["project_id"] == "p1"
