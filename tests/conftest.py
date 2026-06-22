"""
共用 fixtures：
- sample_skills  : 3 個帶有 fingerprint_vector 和 top_concepts 的 KBSkill
- registry_json  : 最小合法 registry JSON 字串（2 個 KB）
- client         : FastAPI TestClient
- two_skill_registry : 含 2 個 KB 的 KBRegistry
"""
import json
import pytest
from models.kb_skill import ConceptScore, KBSkill, KBRegistry


def _make_skill(kb_id, name, description, concepts, vector=None):
    return KBSkill(
        instance_id="local",
        kb_id=kb_id,
        name=name,
        description=description,
        language="zh-TW",
        last_sync="2026-06-22T00:00:00+00:00",
        is_local=True,
        db_name=f"kg_{kb_id[:8]}",
        top_concepts=[ConceptScore(name=c, score=1.0) for c in concepts],
        fingerprint_vector=vector or [],
        entity_count=100,
        relation_count=80,
        document_count=0,
    )


@pytest.fixture
def skill_palantir():
    return _make_skill(
        "kb-palantir",
        "Palantir",
        "Palantir 公司知識",
        ["Palantir", "Foundry", "Gotham", "Karp"],
        vector=[0.5, 0.3, -0.2, 0.1],
    )


@pytest.fixture
def skill_ai():
    return _make_skill(
        "kb-ai",
        "AIAutomation",
        "AI 自動化知識",
        ["AI", "automation", "robots", "agents"],
        vector=[0.1, 0.8, 0.2, -0.1],
    )


@pytest.fixture
def skill_software():
    return _make_skill(
        "kb-sw",
        "SoftwareFramework",
        "軟體框架知識",
        ["Java", "Python", "Ruby", "Spring"],
        vector=[-0.3, 0.1, 0.7, 0.4],
    )


@pytest.fixture
def sample_skills(skill_palantir, skill_ai, skill_software):
    return [skill_palantir, skill_ai, skill_software]


@pytest.fixture
def minimal_registry_json(skill_palantir, skill_ai):
    registry = KBRegistry(
        version="1.0",
        updated_at="2026-06-22T00:00:00+00:00",
        skills=[skill_palantir, skill_ai],
    )
    return registry.model_dump_json()


@pytest.fixture
def two_skill_registry(skill_palantir, skill_ai):
    return KBRegistry(
        version="1.0",
        updated_at="2026-01-01T00:00:00+00:00",
        skills=[skill_palantir, skill_ai],
    )


@pytest.fixture
def client():
    from starlette.testclient import TestClient
    from main import app
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c
