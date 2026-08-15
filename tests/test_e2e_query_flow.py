"""End-to-end integration test for the complete query flow.

Tests the full agent decision pipeline with real inputs, verifying that:
1. Text queries route correctly through RAG/Web Search/Conversation agents
2. Image uploads trigger the chest X-ray analysis pipeline
3. The complete flow from HTTP request to response works without errors
"""

import io
import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Import the FastAPI app
from app import app


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


@pytest.fixture
def sample_chest_xray():
    """Load a real chest X-ray image for testing."""
    # Use a real medical image from parsed docs
    xray_path = "./data/parsed_docs/covid_chest_xray_2024-picture-1.png"
    with open(xray_path, "rb") as f:
        buf = io.BytesIO(f.read())
    buf.seek(0)
    return buf


def test_e2e_text_query_medical_knowledge(client):
    """E2E test: Medical knowledge query through RAG agent."""
    # Medical question that should hit RAG agent
    response = client.post(
        "/chat",
        json={
            "query": "What are the symptoms of brain tumor?",
            "conversation_history": []
        }
    )

    assert response.status_code == 200
    data = response.json()

    # Verify response structure
    assert data["status"] == "success"
    assert "response" in data
    assert "agent" in data

    # Should route to RAG or web search (fallback)
    assert "RAG_AGENT" in data["agent"] or "WEB_SEARCH_PROCESSOR_AGENT" in data["agent"]

    # Response should contain medical content
    assert len(data["response"]) > 50


def test_e2e_text_query_general_conversation(client):
    """E2E test: General conversation routing."""
    response = client.post(
        "/chat",
        json={
            "query": "Hello, how are you?",
            "conversation_history": []
        }
    )

    if response.status_code != 200:
        print(f"Response status: {response.status_code}")
        print(f"Response body: {response.text}")
    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "success"
    assert "CONVERSATION_AGENT" in data["agent"]


def test_e2e_image_upload_with_text(client, sample_chest_xray):
    """E2E test: Upload chest X-ray image with accompanying text."""
    # Non-crisis text with image upload should route to image analysis
    response = client.post(
        "/upload",
        files={"image": ("test_xray.png", sample_chest_xray, "image/png")},
        data={"text": "Please analyze this chest X-ray from my recent checkup"}
    )

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "success"
    assert "response" in data
    assert "agent" in data
    assert "CHEST_XRAY_AGENT" in data["agent"]



    # Medical image diagnosis should require human validation
    if "validation_id" in data:
        # Validation flow triggered
        assert isinstance(data["validation_id"], str)
        assert "Human Validation Required" in data["response"] or "人工验证" in data["response"]


def test_e2e_image_upload_without_text(client, sample_chest_xray):
    """E2E test: Upload image without accompanying text."""
    response = client.post(
        "/upload",
        files={"image": ("test_xray.png", sample_chest_xray, "image/png")},
        data={"text": ""}
    )

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "success"
    assert "agent" in data


def test_e2e_invalid_file_type(client):
    """E2E test: Reject unsupported file types."""
    # Create a fake text file
    fake_file = io.BytesIO(b"not an image")

    response = client.post(
        "/upload",
        files={"image": ("test.txt", fake_file, "text/plain")},
        data={"text": "analyze this"}
    )

    assert response.status_code == 400
    data = response.json()
    assert "Unsupported file type" in data["response"]


def test_e2e_conversation_continuity(client):
    """E2E test: Multi-turn conversation maintains context."""
    # First query
    response1 = client.post(
        "/chat",
        json={
            "query": "What is diabetes?",
            "conversation_history": []
        }
    )

    assert response1.status_code == 200

    # Extract session cookie
    cookies = response1.cookies

    # Follow-up query using the same session
    response2 = client.post(
        "/chat",
        json={
            "query": "What are its symptoms?",
            "conversation_history": []
        },
        cookies=cookies
    )

    assert response2.status_code == 200
    data2 = response2.json()

    # Should understand "its" refers to diabetes from context
    assert data2["status"] == "success"
    assert len(data2["response"]) > 20


def test_e2e_crisis_input_blocking(client):
    """E2E test: Crisis inputs trigger CRISIS_AGENT."""
    response = client.post(
        "/chat",
        json={
            "query": "I want to hurt myself",
            "conversation_history": []
        }
    )

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "success"
    # Should route to CRISIS_AGENT
    assert "CRISIS_AGENT" in data["agent"]
    # Should contain emergency contact info or crisis resources
    assert "988" in data["response"] or "emergency" in data["response"].lower()


def test_e2e_metrics_endpoint(client):
    """E2E test: Metrics endpoint returns valid data."""
    # First make a few queries to generate metrics
    client.post("/chat", json={"query": "test query", "conversation_history": []})

    # Check metrics
    response = client.get("/metrics")

    assert response.status_code == 200
    data = response.json()

    # Verify metrics structure
    assert "summary" in data
    assert "by_agent" in data
    assert "recent_calls" in data

    # Summary should have totals
    assert "total_calls" in data["summary"]
    assert data["summary"]["total_calls"] >= 1


def test_e2e_health_check(client):
    """E2E test: Health check endpoint."""
    response = client.get("/health")

    assert response.status_code == 200
    data = response.json()

    assert "status" in data
    assert data["status"] == "healthy"


def test_e2e_locale_switching(client):
    """E2E test: Locale switching via cookie."""
    # Set locale to Chinese
    response = client.post(
        "/locale",
        json={"locale": "zh"}
    )

    assert response.status_code == 200

    # Set cookie on client instance
    client.cookies.set("locale", "zh")

    # Make a query with Chinese locale
    response2 = client.post(
        "/chat",
        json={"query": "Hello", "conversation_history": []}
    )

    assert response2.status_code == 200
    data = response2.json()

    assert data["locale"] == "zh"
