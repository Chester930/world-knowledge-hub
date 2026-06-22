"""
Integration tests for FastAPI endpoints using TestClient.

所有需要 Neo4j 的端點（/chat, /explore/*）使用 monkeypatch mock 掉 shard 查詢，
不需要真實 DB 連線。
"""
import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from starlette.testclient import TestClient

from main import app
from models.kb_skill import KBRegistry, KBSkill, ConceptScore


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def two_skill_registry(skill_palantir, skill_ai):
    return KBRegistry(
        version="1.0",
        updated_at="2026-01-01T00:00:00+00:00",
        skills=[skill_palantir, skill_ai],
    )


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


# ─── GET /health ─────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_ok(self, client, two_skill_registry, monkeypatch):
        monkeypatch.setattr(
            "services.registry_service.load_registry",
            lambda: two_skill_registry,
        )
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["kb_count"] == 2

    def test_health_empty_registry(self, client, monkeypatch):
        empty = KBRegistry(updated_at="2026-01-01T00:00:00+00:00")
        monkeypatch.setattr(
            "services.registry_service.load_registry",
            lambda: empty,
        )
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["kb_count"] == 0


# ─── GET /registry ────────────────────────────────────────────────────────────

class TestRegistryEndpoint:
    def test_registry_returns_skills(self, client, two_skill_registry, monkeypatch):
        monkeypatch.setattr(
            "routers.world.get_all_skills",
            lambda: two_skill_registry.skills,
        )
        resp = client.get("/registry")
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 2
        names = {s["name"] for s in body["skills"]}
        assert "Palantir" in names
        assert "AIAutomation" in names

    def test_registry_skill_shape(self, client, two_skill_registry, monkeypatch):
        monkeypatch.setattr(
            "routers.world.get_all_skills",
            lambda: two_skill_registry.skills,
        )
        resp = client.get("/registry")
        skill = resp.json()["skills"][0]
        required_keys = {"instance_id", "kb_id", "name", "description", "tags",
                         "top_concepts", "entity_count", "relation_count",
                         "document_count", "last_sync", "is_local"}
        assert required_keys.issubset(skill.keys())

    def test_registry_empty(self, client, monkeypatch):
        monkeypatch.setattr("routers.world.get_all_skills", lambda: [])
        resp = client.get("/registry")
        assert resp.status_code == 200
        assert resp.json()["count"] == 0


# ─── GET /stats ───────────────────────────────────────────────────────────────

class TestStats:
    def test_stats_aggregates_correctly(self, client, two_skill_registry, monkeypatch):
        monkeypatch.setattr(
            "routers.world.get_all_skills",
            lambda: two_skill_registry.skills,
        )
        resp = client.get("/stats")
        assert resp.status_code == 200
        body = resp.json()
        assert body["kb_count"] == 2
        assert body["total_entities"] == 200   # 100 + 100
        assert body["total_relations"] == 160  # 80 + 80
        assert body["total_docs"] == 0
        assert "local" in body["instances"]

    def test_stats_empty(self, client, monkeypatch):
        monkeypatch.setattr("routers.world.get_all_skills", lambda: [])
        resp = client.get("/stats")
        body = resp.json()
        assert body["kb_count"] == 0
        assert body["total_entities"] == 0


# ─── POST /chat ───────────────────────────────────────────────────────────────

class TestChat:
    """SSE endpoint — 讀取串流後解析每一行 data: {...}"""

    def _parse_sse(self, text: str) -> list[dict]:
        events = []
        for line in text.splitlines():
            if line.startswith("data: "):
                try:
                    events.append(json.loads(line[6:]))
                except Exception:
                    pass
        return events

    def test_chat_empty_question(self, client, two_skill_registry, monkeypatch):
        monkeypatch.setattr("routers.world.get_all_skills", lambda: two_skill_registry.skills)
        resp = client.post("/chat", json={"question": ""})
        assert resp.status_code == 200
        events = self._parse_sse(resp.text)
        assert any("error" in e for e in events)

    def test_chat_no_matching_kb(self, client, monkeypatch):
        monkeypatch.setattr("routers.world.get_all_skills", lambda: [])
        resp = client.post("/chat", json={"question": "Palantir 是什麼"})
        assert resp.status_code == 200
        events = self._parse_sse(resp.text)
        assert any("error" in e for e in events)

    def test_chat_route_emits_kg_route(self, client, two_skill_registry, monkeypatch):
        monkeypatch.setattr("routers.world.get_all_skills", lambda: two_skill_registry.skills)

        from services import routing_service as rs
        palantir_skill = two_skill_registry.skills[0]

        monkeypatch.setattr("routers.world.route", lambda q, skills: [
            (palantir_skill, 0.95, ["Palantir"])
        ])

        async def mock_extract(q):
            return ["Palantir"]

        monkeypatch.setattr("routers.world._extract_terms", mock_extract)

        async def mock_query_shard(skill, terms, hops=1):
            return (["Palantir IS_A 公司"], [])

        monkeypatch.setattr("routers.world.query_shard", mock_query_shard)

        async def mock_get_doc(doc_id, max_chars):
            return None

        monkeypatch.setattr("routers.world.get_doc_content", mock_get_doc)

        async def mock_stream(prompt):
            yield "Palantir 是一家科技公司。"

        monkeypatch.setattr("routers.world._stream_llm", mock_stream)

        resp = client.post("/chat", json={"question": "Palantir 是什麼"})
        assert resp.status_code == 200
        events = self._parse_sse(resp.text)

        kg_events = [e for e in events if "kg_route" in e]
        assert len(kg_events) == 1
        assert kg_events[0]["kg_route"][0]["name"] == "Palantir"

        done_events = [e for e in events if e.get("done") is True]
        assert len(done_events) == 1

    def test_chat_svo_facts_in_response(self, client, two_skill_registry, monkeypatch):
        palantir_skill = two_skill_registry.skills[0]
        monkeypatch.setattr("routers.world.get_all_skills", lambda: two_skill_registry.skills)
        monkeypatch.setattr("routers.world.route", lambda q, skills: [
            (palantir_skill, 0.95, [])
        ])

        async def mock_extract(q):
            return ["Palantir"]

        monkeypatch.setattr("routers.world._extract_terms", mock_extract)

        async def mock_query_shard(skill, terms, hops=1):
            return (["Palantir IS_A 公司", "Foundry IS_A 平台"], [])

        monkeypatch.setattr("routers.world.query_shard", mock_query_shard)
        monkeypatch.setattr("routers.world.get_doc_content", AsyncMock(return_value=None))

        async def mock_stream(prompt):
            yield "回答"

        monkeypatch.setattr("routers.world._stream_llm", mock_stream)

        resp = client.post("/chat", json={"question": "Palantir Foundry"})
        events = self._parse_sse(resp.text)
        svo_events = [e for e in events if "svo_facts" in e]
        assert len(svo_events) == 1
        assert "Palantir IS_A 公司" in svo_events[0]["svo_facts"]
