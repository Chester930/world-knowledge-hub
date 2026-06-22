from __future__ import annotations
import logging

from core.config import settings
from models.kb_skill import KBSkill

logger = logging.getLogger(__name__)

_embedding = None


def _get_embedding():
    global _embedding
    if _embedding is None:
        provider = settings.embedding_provider
        if provider == "local":
            from sentence_transformers import SentenceTransformer
            _embedding = SentenceTransformer(settings.local_embedding_model)
        elif provider == "openai":
            from openai import OpenAI
            _embedding = _OpenAIEmbedding()
        elif provider == "ollama":
            _embedding = _OllamaEmbedding()
    return _embedding


def _encode(text: str) -> list[float]:
    emb = _get_embedding()
    if hasattr(emb, "encode"):
        vec = emb.encode(text)
        return vec.tolist() if hasattr(vec, "tolist") else list(vec)
    return emb.encode(text)


def _cosine(v1: list[float], v2: list[float]) -> float:
    if not v1 or not v2:
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = sum(a * a for a in v1) ** 0.5
    n2 = sum(b * b for b in v2) ** 0.5
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return max(-1.0, min(1.0, dot / (n1 * n2)))


def route(query: str, skills: list[KBSkill]) -> list[tuple[KBSkill, float, list[str]]]:
    """
    將問題的 embedding 與每個 KB Skill 的 fingerprint_vector 比對。
    雙層過濾：
      1. 絕對門檻 kg_route_threshold — 過濾明顯不相關的 KB
      2. 相對門檻 kg_route_ratio — 只保留 score >= top_score * ratio 的 KB
    """
    if not skills:
        return []

    try:
        query_vec = _encode(query)
    except Exception as e:
        logger.warning(f"問題 embedding 失敗，fallback 到文字比對：{e}")
        return _text_route(query, skills)

    candidates: list[tuple[KBSkill, float, list[str]]] = []
    for skill in skills:
        if skill.fingerprint_vector:
            score = _cosine(query_vec, skill.fingerprint_vector)
            matched = [
                c.name for c in skill.top_concepts
                if c.name.lower() in query.lower()
            ]
        elif skill.top_concepts:
            matched = [c.name for c in skill.top_concepts if c.name.lower() in query.lower()]
            score = len(matched) / max(len(skill.top_concepts), 1)
        else:
            continue

        if score >= settings.kg_route_threshold:
            candidates.append((skill, round(score, 4), matched))

    if not candidates:
        return []

    candidates.sort(key=lambda x: x[1], reverse=True)
    top_score = candidates[0][1]
    ratio_floor = top_score * settings.kg_route_ratio

    results = [c for c in candidates if c[1] >= ratio_floor]
    return results[:settings.max_kg_per_query]


def _text_route(query: str, skills: list[KBSkill]) -> list[tuple[KBSkill, float, list[str]]]:
    """Fallback：以關鍵字比對 top_concepts 名稱。"""
    q = query.lower()
    results = []
    for skill in skills:
        matched = [c.name for c in skill.top_concepts if c.name.lower() in q]
        if matched:
            score = len(matched) / max(len(skill.top_concepts), 1)
            results.append((skill, round(score, 4), matched))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:settings.max_kg_per_query]


# ── Lightweight embedding wrappers ────────────────────────────────────────────

class _OpenAIEmbedding:
    def __init__(self):
        from openai import OpenAI
        self._client = OpenAI(api_key=settings.openai_api_key)

    def encode(self, text: str) -> list[float]:
        resp = self._client.embeddings.create(
            model=settings.openai_embedding_model, input=text
        )
        return resp.data[0].embedding


class _OllamaEmbedding:
    def encode(self, text: str) -> list[float]:
        import urllib.request
        import json
        payload = json.dumps({"model": settings.ollama_embedding_model, "prompt": text}).encode()
        req = urllib.request.Request(
            f"{settings.ollama_base_url}/api/embeddings",
            data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())["embedding"]
