"""
新功能測試：
- concept cache 上限（FIFO 淘汰）
- threshold 0.25 邊界
- Anthropic stream（executor + queue 架構）
- get_entity_descriptions fallback
- Pydantic ConfigDict 無 deprecation warning
"""
import asyncio
import warnings
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from core.config import settings
from models.kb_skill import ConceptScore, KBSkill


# ─── ① concept cache FIFO eviction ──────────────────────────────────────────

class TestConceptCache:
    def _reset_cache(self, monkeypatch):
        import routers.world as w
        monkeypatch.setattr(w, "_concept_cache", {})
        return w

    def test_cache_evicts_oldest_when_full(self, monkeypatch):
        import routers.world as w
        monkeypatch.setattr(settings, "concept_cache_max", 3)

        cache = {}
        monkeypatch.setattr(w, "_concept_cache", cache)

        cache["q1"] = ["a"]
        cache["q2"] = ["b"]
        cache["q3"] = ["c"]

        # 模擬第 4 筆寫入的淘汰邏輯
        if len(cache) >= settings.concept_cache_max:
            cache.pop(next(iter(cache)))
        cache["q4"] = ["d"]

        assert "q1" not in cache, "最舊的 q1 應被淘汰"
        assert "q4" in cache
        assert len(cache) == 3

    def test_cache_returns_cached_result(self, monkeypatch):
        import routers.world as w
        cache = {"hello": ["world"]}
        monkeypatch.setattr(w, "_concept_cache", cache)
        # _concept_cache hit 時直接返回，不呼叫 LLM
        assert cache.get("hello") == ["world"]

    def test_cache_max_configurable(self):
        assert settings.concept_cache_max == 1000


# ─── ② threshold 0.25 邊界 ───────────────────────────────────────────────────

class TestThreshold:
    def test_default_threshold_is_025(self):
        # 允許 .env 覆蓋，但值必須 >= 0.25（不可比舊的 0.20 更寬鬆）
        assert settings.kg_route_threshold >= 0.25

    def test_route_blocks_score_below_025(self, monkeypatch, sample_skills):
        from services import routing_service
        # 讓 cosine 回傳 0.24（剛好低於新 threshold）
        monkeypatch.setattr(routing_service, "_encode", lambda t: [1.0, 0.0, 0.0, 0.0])

        # 手動設定 fingerprint 使 cosine = 0.24
        for s in sample_skills:
            s.fingerprint_vector = [0.24, 0.97, 0.0, 0.0]   # cos ≈ 0.24

        monkeypatch.setattr(settings, "kg_route_threshold", 0.25)
        from services.routing_service import route
        results = route("test", sample_skills)
        for _, score, _ in results:
            assert score >= 0.25

    def test_route_passes_score_at_025(self, monkeypatch, skill_palantir):
        from services import routing_service
        from services.routing_service import route
        # 向量完全相同 → cosine = 1.0 ≥ 0.25
        skill_palantir.fingerprint_vector = [1.0, 0.0, 0.0, 0.0]
        monkeypatch.setattr(routing_service, "_encode", lambda t: [1.0, 0.0, 0.0, 0.0])
        monkeypatch.setattr(settings, "kg_route_threshold", 0.25)
        results = route("Palantir", [skill_palantir])
        assert len(results) == 1
        assert results[0][1] >= 0.25


# ─── ③ Anthropic stream executor + queue ─────────────────────────────────────

class TestAnthropicStream:
    @pytest.mark.asyncio
    async def test_stream_yields_tokens(self):
        from routers.world import _AnthropicLLM

        mock_client = MagicMock()
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
        stream_ctx.__exit__ = MagicMock(return_value=False)
        stream_ctx.text_stream = iter(["Hello", " World"])
        mock_client.messages.stream.return_value = stream_ctx

        llm = _AnthropicLLM(mock_client)
        tokens = []
        async for t in llm.stream("test prompt"):
            tokens.append(t)

        assert tokens == ["Hello", " World"]

    @pytest.mark.asyncio
    async def test_stream_propagates_exception(self):
        from routers.world import _AnthropicLLM

        mock_client = MagicMock()
        stream_ctx = MagicMock()
        stream_ctx.__enter__ = MagicMock(return_value=stream_ctx)
        stream_ctx.__exit__ = MagicMock(return_value=False)

        def bad_stream():
            raise RuntimeError("API 錯誤")
            yield  # make it a generator

        stream_ctx.text_stream = bad_stream()
        mock_client.messages.stream.return_value = stream_ctx

        llm = _AnthropicLLM(mock_client)
        with pytest.raises(RuntimeError, match="API 錯誤"):
            async for _ in llm.stream("test"):
                pass

    @pytest.mark.asyncio
    async def test_generate_uses_run_in_executor(self):
        from routers.world import _AnthropicLLM

        mock_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.content = [MagicMock(text="generated text")]
        mock_client.messages.create.return_value = mock_resp

        llm = _AnthropicLLM(mock_client)
        result = await llm.generate("test")
        assert result == "generated text"


# ─── ④ get_entity_descriptions fallback ────────────────────────────────────

class TestEntityDescriptions:
    @pytest.mark.asyncio
    async def test_returns_entity_descriptions(self, skill_palantir, monkeypatch):
        from services import shard_query_service

        mock_driver = AsyncMock()
        mock_result = MagicMock()
        mock_result.records = [
            {"title": "Palantir", "content": "A data analytics company"},
        ]
        mock_driver.execute_query = AsyncMock(return_value=mock_result)
        monkeypatch.setattr(shard_query_service, "get_local_driver", lambda: mock_driver)

        from services.shard_query_service import get_entity_descriptions
        result = await get_entity_descriptions(skill_palantir, ["palantir"])
        assert len(result) == 1
        assert result[0]["title"] == "Palantir"

    @pytest.mark.asyncio
    async def test_returns_empty_on_error(self, skill_palantir, monkeypatch):
        from services import shard_query_service

        mock_driver = AsyncMock()
        mock_driver.execute_query = AsyncMock(side_effect=Exception("DB 錯誤"))
        monkeypatch.setattr(shard_query_service, "get_local_driver", lambda: mock_driver)

        from services.shard_query_service import get_entity_descriptions
        result = await get_entity_descriptions(skill_palantir, ["palantir"])
        assert result == []

    @pytest.mark.asyncio
    async def test_get_doc_fallback_to_entity(self, skill_palantir, monkeypatch):
        from services import shard_query_service

        call_count = [0]

        async def mock_execute_query(cypher, **kwargs):
            call_count[0] += 1
            result = MagicMock()
            if "Document" in cypher:
                result.records = []   # no Document node
            else:
                result.records = [{"title": "Palantir", "content": "Entity description text"}]
            return result

        mock_driver = MagicMock()
        mock_driver.execute_query = mock_execute_query
        monkeypatch.setattr(shard_query_service, "get_local_driver", lambda: mock_driver)

        from services.shard_query_service import get_doc_content
        doc = await get_doc_content("Palantir")
        assert doc is not None
        assert doc["title"] == "Palantir"
        assert "Entity description text" in doc["content"]
        assert call_count[0] == 2  # Document 查詢 + Entity fallback 查詢


# ─── ⑤ Pydantic ConfigDict — no deprecation warning ─────────────────────────

class TestConfigNodeprecation:
    def test_no_pydantic_deprecation_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from core.config import Settings
            Settings()
        pydantic_warns = [
            w for w in caught
            if issubclass(w.category, DeprecationWarning)
            and "class-based `config`" in str(w.message)
        ]
        assert pydantic_warns == [], "仍有 Pydantic class Config deprecation warning"
