"""
Unit tests for services/registry_service.py and models/kb_skill.py

使用 tmp_path（pytest 內建 fixture）寫暫存 JSON，不需要真實 registry 檔案。
"""
import json
import pytest
from pathlib import Path

from models.kb_skill import ConceptScore, KBSkill, KBRegistry
from services import registry_service
from core.config import settings


# ─── Model validation ────────────────────────────────────────────────────────

class TestModels:
    def test_kb_skill_required_fields(self):
        skill = KBSkill(
            instance_id="local",
            kb_id="kb-001",
            name="TestKB",
            last_sync="2026-01-01T00:00:00+00:00",
        )
        assert skill.kb_id == "kb-001"
        assert skill.top_concepts == []
        assert skill.fingerprint_vector == []
        assert skill.is_local is True

    def test_concept_score(self):
        c = ConceptScore(name="AI", score=0.95)
        assert c.name == "AI"
        assert c.score == pytest.approx(0.95)

    def test_kb_registry_default_empty(self):
        registry = KBRegistry(updated_at="2026-01-01T00:00:00+00:00")
        assert registry.skills == []
        assert registry.version == "1.0"

    def test_kb_registry_with_skills(self, sample_skills):
        registry = KBRegistry(
            updated_at="2026-01-01T00:00:00+00:00",
            skills=sample_skills,
        )
        assert len(registry.skills) == 3

    def test_kb_skill_optional_fields_default(self):
        skill = KBSkill(
            instance_id="i1",
            kb_id="k1",
            name="N",
            last_sync="2026-01-01T00:00:00+00:00",
        )
        assert skill.aura_uri is None
        assert skill.read_token is None
        assert skill.db_name is None
        assert skill.tags == []


# ─── Registry loading from file ───────────────────────────────────────────────

class TestRegistryLoadFromFile:
    def test_load_valid_registry(self, tmp_path, minimal_registry_json, monkeypatch):
        reg_file = tmp_path / "registry.json"
        reg_file.write_text(minimal_registry_json, encoding="utf-8")
        monkeypatch.setattr(settings, "registry_path", str(reg_file))
        monkeypatch.setattr(settings, "registry_url", "")

        registry = registry_service.load_registry()
        assert len(registry.skills) == 2
        names = {s.name for s in registry.skills}
        assert "Palantir" in names
        assert "AIAutomation" in names

    def test_load_missing_file_returns_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings, "registry_path", str(tmp_path / "nonexistent.json"))
        monkeypatch.setattr(settings, "registry_url", "")

        registry = registry_service.load_registry()
        assert registry.skills == []

    def test_load_malformed_json_returns_empty(self, tmp_path, monkeypatch):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("{ this is not valid json }", encoding="utf-8")
        monkeypatch.setattr(settings, "registry_path", str(bad_file))
        monkeypatch.setattr(settings, "registry_url", "")

        registry = registry_service.load_registry()
        assert registry.skills == []

    def test_load_empty_skills_array(self, tmp_path, monkeypatch):
        data = {"version": "1.0", "updated_at": "2026-01-01T00:00:00+00:00", "skills": []}
        reg_file = tmp_path / "registry.json"
        reg_file.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(settings, "registry_path", str(reg_file))
        monkeypatch.setattr(settings, "registry_url", "")

        registry = registry_service.load_registry()
        assert registry.skills == []

    def test_get_all_skills_returns_list(self, tmp_path, minimal_registry_json, monkeypatch):
        reg_file = tmp_path / "registry.json"
        reg_file.write_text(minimal_registry_json, encoding="utf-8")
        monkeypatch.setattr(settings, "registry_path", str(reg_file))
        monkeypatch.setattr(settings, "registry_url", "")

        skills = registry_service.get_all_skills()
        assert isinstance(skills, list)
        assert len(skills) == 2

    def test_registry_preserves_fingerprint_vector(self, tmp_path, monkeypatch):
        skill = KBSkill(
            instance_id="local",
            kb_id="kb-vec",
            name="VecKB",
            last_sync="2026-01-01T00:00:00+00:00",
            fingerprint_vector=[0.1, -0.2, 0.3],
        )
        registry = KBRegistry(updated_at="2026-01-01T00:00:00+00:00", skills=[skill])
        reg_file = tmp_path / "registry.json"
        reg_file.write_text(registry.model_dump_json(), encoding="utf-8")
        monkeypatch.setattr(settings, "registry_path", str(reg_file))
        monkeypatch.setattr(settings, "registry_url", "")

        loaded = registry_service.get_all_skills()
        assert len(loaded[0].fingerprint_vector) == 3
        assert loaded[0].fingerprint_vector[0] == pytest.approx(0.1)


# ─── Registry from actual registry_local.json ────────────────────────────────

class TestLocalRegistryFile:
    """讀取專案實際的 registry_local.json 驗證格式正確。"""

    def test_local_registry_loads(self, tmp_path, monkeypatch):
        import os
        local = Path(__file__).parent.parent / "registry_local.json"
        if not local.exists():
            pytest.skip("registry_local.json 不存在")
        monkeypatch.setattr(settings, "registry_path", str(local))
        monkeypatch.setattr(settings, "registry_url", "")

        skills = registry_service.get_all_skills()
        assert len(skills) >= 1

    def test_local_registry_has_fingerprint_vectors(self, monkeypatch):
        local = Path(__file__).parent.parent / "registry_local.json"
        if not local.exists():
            pytest.skip("registry_local.json 不存在")
        monkeypatch.setattr(settings, "registry_path", str(local))
        monkeypatch.setattr(settings, "registry_url", "")

        skills = registry_service.get_all_skills()
        for s in skills:
            assert len(s.fingerprint_vector) > 0, f"{s.name} 缺少 fingerprint_vector"

    def test_local_registry_kb_names(self, monkeypatch):
        local = Path(__file__).parent.parent / "registry_local.json"
        if not local.exists():
            pytest.skip("registry_local.json 不存在")
        monkeypatch.setattr(settings, "registry_path", str(local))
        monkeypatch.setattr(settings, "registry_url", "")

        names = {s.name for s in registry_service.get_all_skills()}
        expected = {"Palantir", "AIAutomation", "SoftwareFramework", "DesignMaterial"}
        assert names == expected
