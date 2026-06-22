"""
Unit tests for services/routing_service.py

不需要 Neo4j、LLM 或 SentenceTransformer：
- _cosine()      : 純數學，直接測試
- _text_route()  : 關鍵字比對，不呼叫 embedding
- route()        : 透過 monkeypatch 替換 _encode，避免載入模型
"""
import math
import pytest

from services import routing_service
from services.routing_service import _cosine, _text_route, route
from core.config import settings


# ─── _cosine ─────────────────────────────────────────────────────────────────

class TestCosine:
    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.0]
        assert _cosine(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        assert _cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        assert _cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)

    def test_empty_vector_returns_zero(self):
        assert _cosine([], [1.0, 0.0]) == 0.0
        assert _cosine([1.0, 0.0], []) == 0.0

    def test_zero_magnitude_returns_zero(self):
        assert _cosine([0.0, 0.0], [1.0, 1.0]) == 0.0

    def test_clamped_to_minus_one(self):
        result = _cosine([-1.0, 0.0], [1.0, 0.0])
        assert result >= -1.0

    def test_clamped_to_plus_one(self):
        result = _cosine([1.0, 0.0], [1.0, 0.0])
        assert result <= 1.0

    def test_known_value(self):
        # [1,1] vs [1,0] → cos(45°) = 1/sqrt(2) ≈ 0.7071
        result = _cosine([1.0, 1.0], [1.0, 0.0])
        assert result == pytest.approx(1 / math.sqrt(2), rel=1e-5)


# ─── _text_route ──────────────────────────────────────────────────────────────

class TestTextRoute:
    def test_exact_match(self, sample_skills):
        results = _text_route("Palantir 的 Foundry 產品", sample_skills)
        assert len(results) >= 1
        assert results[0][0].name == "Palantir"

    def test_no_match_returns_empty(self, sample_skills):
        results = _text_route("XYZ 無意義查詢 ABC", sample_skills)
        assert results == []

    def test_matched_concepts_included(self, sample_skills):
        results = _text_route("AI automation 應用", sample_skills)
        assert any(r[0].name == "AIAutomation" for r in results)
        ai_result = next(r for r in results if r[0].name == "AIAutomation")
        matched = ai_result[2]
        assert "AI" in matched or "automation" in matched

    def test_result_sorted_by_score_desc(self, sample_skills):
        results = _text_route("Java Python Spring AI", sample_skills)
        scores = [r[1] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_max_kg_per_query_respected(self, sample_skills, monkeypatch):
        monkeypatch.setattr(settings, "max_kg_per_query", 1)
        results = _text_route("Java Python AI Palantir robots automation", sample_skills)
        assert len(results) <= 1

    def test_empty_skills_returns_empty(self):
        assert _text_route("任何問題", []) == []


# ─── route() with monkeypatched _encode ────────────────────────────────────────

class TestRoute:
    def _patch_encode(self, monkeypatch, vector):
        """替換 _encode 讓 route() 不需要真實 embedding 模型。"""
        monkeypatch.setattr(routing_service, "_encode", lambda text: vector)

    def test_route_selects_best_match(self, monkeypatch, sample_skills):
        # 查詢向量與 skill_palantir 的 [0.5, 0.3, -0.2, 0.1] 最接近
        self._patch_encode(monkeypatch, [0.5, 0.3, -0.2, 0.1])
        results = route("Palantir 是什麼", sample_skills)
        assert len(results) >= 1
        assert results[0][0].name == "Palantir"

    def test_route_returns_score_between_neg1_and_1(self, monkeypatch, sample_skills):
        self._patch_encode(monkeypatch, [0.1, 0.2, 0.3, 0.4])
        results = route("任何問題", sample_skills)
        for _, score, _ in results:
            assert -1.0 <= score <= 1.0

    def test_route_empty_skills(self, monkeypatch):
        self._patch_encode(monkeypatch, [0.1, 0.2])
        assert route("問題", []) == []

    def test_route_applies_absolute_threshold(self, monkeypatch, sample_skills, tmp_path):
        # 讓所有 cosine 都 < threshold（接近正交向量）
        # Palantir 向量 = [0.5, 0.3, -0.2, 0.1]
        # 找一個與所有 fingerprint 都正交的向量很難，所以改為調高 threshold
        monkeypatch.setattr(settings, "kg_route_threshold", 0.9999)
        self._patch_encode(monkeypatch, [0.5, 0.3, -0.2, 0.1])
        results = route("Palantir", sample_skills)
        # 只有 cosine=1.0 的才能通過 0.9999，也就是與自身完全相同才過
        for _, score, _ in results:
            assert score >= 0.9999

    def test_route_applies_relative_ratio(self, monkeypatch, sample_skills):
        # 讓 Palantir score=1.0, AI score=0.5（低於 ratio_floor = 1.0 * 0.92 = 0.92）
        call_count = [0]
        vectors = {
            "Palantir": [0.5, 0.3, -0.2, 0.1],
            "AIAutomation": [0.1, 0.8, 0.2, -0.1],
            "SoftwareFramework": [-0.3, 0.1, 0.7, 0.4],
        }

        def mock_encode(text):
            # 回傳 Palantir 向量，使與 Palantir 完全匹配
            return [0.5, 0.3, -0.2, 0.1]

        monkeypatch.setattr(routing_service, "_encode", mock_encode)
        monkeypatch.setattr(settings, "kg_route_ratio", 0.99)
        results = route("Palantir", sample_skills)
        # Palantir score ≈ 1.0, 其他 KB 的 score << 0.99 * 1.0，應被過濾掉
        names = [r[0].name for r in results]
        assert "Palantir" in names
        # AIAutomation 與 Palantir 的向量不夠像，應該不在結果中（或分數較低）
        for name in names:
            assert name == "Palantir"

    def test_route_fallback_to_text_on_encode_error(self, monkeypatch, sample_skills):
        def bad_encode(text):
            raise RuntimeError("embedding 失敗")
        monkeypatch.setattr(routing_service, "_encode", bad_encode)
        # fallback 走 _text_route，應回傳空（無關鍵字匹配）
        results = route("XYZ 無意義", sample_skills)
        assert isinstance(results, list)

    def test_route_skill_without_fingerprint_uses_text(self, monkeypatch, skill_palantir):
        # 去掉 fingerprint_vector，讓 routing 走文字比對分支
        skill_palantir.fingerprint_vector = []
        self._patch_encode(monkeypatch, [0.5, 0.3])
        results = route("Palantir Foundry", [skill_palantir])
        # 文字比對有 Palantir 和 Foundry 命中
        assert len(results) >= 1

    def test_route_max_results_capped(self, monkeypatch, sample_skills):
        monkeypatch.setattr(settings, "max_kg_per_query", 1)
        self._patch_encode(monkeypatch, [0.3, 0.4, 0.3, 0.2])
        results = route("AI Palantir Java", sample_skills)
        assert len(results) <= 1
